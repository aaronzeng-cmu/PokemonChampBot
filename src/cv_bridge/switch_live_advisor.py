"""Live Nintendo Switch 1.3.0 read-only shadow advisor for Regulation M-D VGC.

Captures 1920x1080 frames from OBS Virtual Camera (recommended when recording in OBS),
direct UGREEN 25854 UVC capture, or an offline .mkv/.mp4 recording; runs calibrated
Switch 1.3.0 CV perception, maintains persistent match state (Team Preview, active HP,
bench & fainted tracking, Mega Evolution lock, weather/terrain/screens/Tailwind/Trick Room,
and revealed opponent abilities/items/moves), and emits Top-K human-readable action
recommendations from the promoted NativeSlotPolicyV2 checkpoint via native pikapro 0.3.0.

Read-only shadow mode only: never sends controller/emulator input.
"""
from __future__ import annotations

import difflib
import hashlib
import itertools
import json
import math
import queue
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from config.regulation import REGULATION
from src.cv_bridge.opp_item_inference import OppItemEvidence
from src.cv_bridge.perception import PerceptionModule
from src.doubles.selfplay.common import parameter_hash
from src.doubles.selfplay.md_channel_session import (
    ChampionsActionSpace,
    ShowdownChannelSession,
    TYPES,
    champions_vgc_action_table,
    champions_vgc_columns,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro
from src.doubles.selfplay.public_status import ActiveHistory, PublicStatus

ROOT = Path(__file__).resolve().parents[2]
# Promoted Dec 8: v3 (26.21M games). v2 stays at cluster_artifacts/md_tranche_v2_5m_85md_seed0/ for A/B.
DEFAULT_CHECKPOINT = ROOT / "cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt"
DEFAULT_TEAM_PATH = ROOT / "teams" / REGULATION.team_filename
DEFAULT_TEAM_POOL_DIR = ROOT / "teams" / REGULATION.switch_roster_dirname
DEFAULT_DEX_PATH = ROOT / "data" / REGULATION.slug / "showdown_dex_fa76963.json"
# A Team Preview slot changes its voted species only when the new read leads the current one by this many frames.
TP_VOTE_SWITCH_MARGIN = 2
DEFAULT_LOG_ROOT = ROOT / "logs/switch_live"

_NATURE_MODS: dict[str, tuple[str | None, str | None]] = {
    "hardy": (None, None), "lonely": ("atk", "def"), "brave": ("atk", "spe"),
    "adamant": ("atk", "spa"), "naughty": ("atk", "spd"), "bold": ("def", "atk"),
    "docile": (None, None), "relaxed": ("def", "spe"), "impish": ("def", "spa"),
    "lax": ("def", "spd"), "timid": ("spe", "atk"), "hasty": ("spe", "def"),
    "serious": (None, None), "jolly": ("spe", "spa"), "naive": ("spe", "spd"),
    "modest": ("spa", "atk"), "mild": ("spa", "def"), "quiet": ("spa", "spe"),
    "bashful": (None, None), "rash": ("spa", "spd"), "calm": ("spd", "atk"),
    "gentle": ("spd", "def"), "sassy": ("spd", "spe"), "careful": ("spd", "spa"),
    "quirky": (None, None),
}

_FIELD_KEYWORDS: tuple[tuple[str, str, str], ...] = (
    ("grassy terrain", "terrain", "Grassy Terrain"),
    ("electric terrain", "terrain", "Electric Terrain"),
    ("psychic terrain", "terrain", "Psychic Terrain"),
    ("misty terrain", "terrain", "Misty Terrain"),
    ("aurora veil", "side_condition", "Aurora Veil"),
    ("light screen", "side_condition", "Light Screen"),
    ("trick room", "pseudo_weather", "Trick Room"),
    ("harsh sunlight", "weather", "SunnyDay"),
    ("sandstorm", "weather", "Sandstorm"),
    ("tailwind", "side_condition", "Tailwind"),
    ("reflect", "side_condition", "Reflect"),
    ("sunlight", "weather", "SunnyDay"),
    ("snow", "weather", "Snow"),
    ("rain", "weather", "RainDance"),
    ("sun", "weather", "SunnyDay"),
)

_WEBCAM_EXCLUSIONS = ("nexigo", "webcam", "integrated camera", "facetime", "logitech", "brio")

PROTECT_STALL_MOVES: frozenset[str] = frozenset({
    "protect",
    "detect",
    "kingsshield",
    "spikyshield",
    "banefulbunker",
    "silktrap",
    "burningbulwark",
    "obstruct",
    "endure",
})

PARTIAL_TRAP_MOVES: frozenset[str] = frozenset({
    "whirlpool",
    "firespin",
    "magmastorm",
    "sandtomb",
    "infestation",
    "wrap",
    "bind",
    "clamp",
    "snaptrap",
    "thundercage",
})

FULL_TRAP_MOVES: frozenset[str] = frozenset({
    "meanlook",
    "block",
    "spiderweb",
    "anchorshot",
    "spiritshackle",
    "jawlock",
    "octolock",
    "noretreat",
    "fairylock",
})

# Trapping moves whose effect immediately ends when the trapper leaves the field or faints.
SOURCE_BOUND_TRAP_MOVES: frozenset[str] = PARTIAL_TRAP_MOVES | frozenset({
    "meanlook",
    "block",
    "spiderweb",
    "jawlock",
    "octolock",
})

# Move restrictions the opponent puts on our active Pokemon (Encore, Taunt, Disable). The end line is
# logged ("ended its encore", "shook off the taunt", "is no longer disabled"); these turn counts are only
# a fallback when OCR misses it. Dec 8 23:25 B5: Registeel's Encores ran T5-T8 and T9-T11, so the
# fallback drops Encore/Taunt 4 turns after the turn they started.
ENCORE_FALLBACK_TURNS = 4
TAUNT_FALLBACK_TURNS = 4
DISABLE_FALLBACK_TURNS = 5

# Held items used up when they activate. Berries (and Gems) are matched by name; Leftovers, Life Orb,
# Choice items, Mega Stones and the like are never consumed.
SINGLE_USE_ITEMS: frozenset[str] = frozenset({
    "focussash", "whiteherb", "mentalherb", "powerherb", "mirrorherb", "weaknesspolicy",
    "blunderpolicy", "airballoon", "redcard", "ejectbutton", "ejectpack", "throatspray",
    "roomservice", "adrenalineorb", "electricseed", "grassyseed", "mistyseed", "psychicseed",
    "boosterenergy", "absorbbulb", "cellbattery", "luminousmoss", "snowball", "berryjuice",
})

# A line naming our item without using it up (Frisk, Air Balloon on entry, Trick/Switcheroo).
_ITEM_MENTION_NOT_USED = ("frisk", "found its", "floats in the air", "obtained", "switched items", "is holding")
# A line where our item is taken or destroyed (Knock Off, Thief/Covet, Bug Bite/Pluck, Incinerate).
_ITEM_LOST_WORDS = ("knocked off", "stole", "burned up", "burnt up", "incinerated")


def is_single_use_item(item_id: str) -> bool:
    """True for held items that are gone after they activate once."""
    iid = to_id(item_id or "")
    return bool(iid) and (iid.endswith("berry") or iid.endswith("gem") or iid in SINGLE_USE_ITEMS)


def side_condition_lines(mem: Any, username: str = "CalmMindVGC") -> list[str]:
    """Mirror Showdown's -sidestart labels. Pikapro silently ignores 'move: Reflect'."""
    lines = []
    for side, conditions in ((f"p1: {username}", mem.own_side_conditions),
                             ("p2: Opponent", getattr(mem, "opp_side_conditions", ()))):
        for name in sorted(conditions):
            effect = "Reflect" if to_id(name) == "reflect" else f"move: {name}"
            lines.append(f"|-sidestart|{side}|{effect}")
    return lines


def own_request_item(mem: Any, spec: Any) -> str:
    """Item id for our ``|request|`` side entry: empty once the item was used up or taken (as Showdown sends)."""
    return "" if spec.species_id in getattr(mem, "own_consumed_items", {}) else spec.item_id


def own_enditem_line(mem: Any, slot_lbl: str, spec: Any) -> str | None:
    """``|-enditem|`` protocol line for an active Pokemon whose item is gone, else None."""
    gone = getattr(mem, "own_consumed_items", {}).get(spec.species_id)
    if not gone:
        return None
    eat = "|[eat]" if to_id(gone).endswith("berry") else ""
    return f"|-enditem|{slot_lbl}: {spec.species}|{gone}{eat}"


def to_id(text: str | None) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def resolve_mega_species_id(
    sp_id: str,
    item_id: str,
    species_dex: dict[str, Any],
    items_dex: dict[str, Any] | None = None,
) -> str | None:
    """Resolve the exact Mega Evolution species_id for ``(sp_id, item_id)`` (e.g. ``floetteeternal`` -> ``floettemega``, ``raichu`` + ``raichunitey`` -> ``raichumegay``)."""
    sp = to_id(sp_id)
    it = to_id(item_id)
    if not sp or not it:
        return None
    idata = (items_dex or {}).get(it)
    if isinstance(idata, dict) and idata.get("megaStone"):
        cand = to_id(str(idata["megaStone"]))
        if cand in species_dex:
            return cand
    if not it.endswith(("ite", "itex", "itey", "iteg", "itez")) or it in ("eviolite", "floatstone"):
        return None

    cands: list[str] = []
    for suf in ("mega", "megax", "megay", "megaz"):
        k = f"{sp}{suf}"
        if k in species_dex and k not in cands:
            cands.append(k)
    for k, v in species_dex.items():
        if not isinstance(v, dict):
            continue
        forme = str(v.get("forme") or "")
        if forme.startswith("Mega") and to_id(str(v.get("changesFrom") or "")) == sp and k not in cands:
            cands.append(k)
    if not cands:
        return None
    if it.endswith("itex"):
        for c in cands:
            if c.endswith("megax"):
                return c
    elif it.endswith("itey"):
        for c in cands:
            if c.endswith("megay"):
                return c
    elif it.endswith("itez"):
        for c in cands:
            if c.endswith("megaz"):
                return c
    for c in cands:
        if c.endswith("mega"):
            return c
    return cands[0]


def is_mega_form_of(
    raw_sp: str | None,
    base_sp: str | None,
    dex: dict[str, Any] | None = None,
) -> bool:
    """Return True when ``raw_sp`` is a Mega Evolution of ``base_sp`` (incl. ``floettemega`` for ``floetteeternal``)."""
    r = to_id(raw_sp)
    b = to_id(base_sp)
    if not r or not b or not r.endswith(("mega", "megax", "megay", "megaz")):
        return False
    if r.startswith(b):
        return True
    if dex is not None:
        entry = (dex.get("species") or {}).get(r)
        if isinstance(entry, dict) and to_id(str(entry.get("changesFrom") or "")) == b:
            return True
    stem = re.sub(r"mega[xyz]?$", "", r)
    return len(stem) >= 4 and b.startswith(stem)


def list_video_devices() -> list[dict[str, Any]]:
    """Enumerate Windows DirectShow cameras with friendly names and OpenCV indices."""
    devices: list[dict[str, Any]] = []
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        for cam in enumerate_cameras(cv2.CAP_DSHOW):
            devices.append({
                "index": int(cam.index),
                "name": str(cam.name),
                "path": str(cam.path or ""),
                "backend": "DSHOW",
            })
        return devices
    except Exception:
        pass
    # Fallback probe if cv2_enumerate_cameras isn't installed
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            devices.append({"index": i, "name": f"Camera {i}", "path": "", "backend": "DSHOW"})
            cap.release()
    return devices


def resolve_camera_source(source: str) -> tuple[int | str, str]:
    """Resolve 'obs', 'ugreen', 'auto', numeric index, or substring to an OpenCV source."""
    s = str(source).strip()
    if s.isdigit():
        idx = int(s)
        cams = list_video_devices()
        match = next((c["name"] for c in cams if c["index"] == idx), f"Camera {idx}")
        return idx, match

    cams = list_video_devices()
    low = s.lower()

    def _find_by_keywords(keys: tuple[str, ...]) -> dict[str, Any] | None:
        for cam in cams:
            cname = cam["name"].lower()
            if any(k in cname for k in keys):
                return cam
        return None

    if low in ("obs", "obs-virtual", "virtual"):
        found = _find_by_keywords(("obs virtual", "obs-camera"))
        if found is None:
            raise RuntimeError(
                "OBS Virtual Camera not found in DirectShow devices. "
                "Open OBS Studio and click 'Start Virtual Camera' (or use --source ugreen)."
            )
        return int(found["index"]), found["name"]

    if low in ("ugreen", "capture", "hdmi"):
        found = _find_by_keywords(("ugreen", "25854", "capture", "hdmi", "elgato", "avermedia"))
        if found is None:
            raise RuntimeError(
                f"UGREEN / HDMI capture card not found. Available devices: {[c['name'] for c in cams]}"
            )
        return int(found["index"]), found["name"]

    if low == "auto":
        # Prefer OBS Virtual Camera when active (allows simultaneous OBS .mkv recording),
        # otherwise UGREEN capture card. Never open a user's personal webcam!
        for preferred in (("obs virtual", "obs-camera"), ("ugreen", "25854", "capture", "hdmi")):
            found = _find_by_keywords(preferred)
            if found is None:
                continue
            cap = cv2.VideoCapture(int(found["index"]), cv2.CAP_DSHOW)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                ok, fr = cap.read()
                cap.release()
                if ok and fr is not None and float(fr.std()) > 2.0:
                    return int(found["index"]), found["name"]
        # Even if signal is currently dark/idle, default to OBS if present else UGREEN
        found = _find_by_keywords(("obs virtual",)) or _find_by_keywords(("ugreen", "25854"))
        if found is not None:
            return int(found["index"]), found["name"]
        raise RuntimeError(f"No Switch capture source found. Available: {[c['name'] for c in cams]}")

    # Explicit substring match
    for cam in cams:
        if low in cam["name"].lower():
            return int(cam["index"]), cam["name"]
    raise RuntimeError(f"Capture source {source!r} not found. Available: {[c['name'] for c in cams]}")


@dataclass
class OwnMonSpec:
    slot_index: int  # 0..5
    species: str
    species_id: str
    gender: str
    item: str
    item_id: str
    ability: str
    ability_id: str
    nature: str
    evs: dict[str, int]
    moves: list[str]
    move_ids: list[str]
    stats: dict[str, int]
    max_hp: int
    can_mega: bool
    mega_stone_id: str | None
    is_choice_item: bool
    mega_species_id: str | None = None

    @property
    def details(self) -> str:
        parts = [self.species, "L50"]
        if self.gender in ("M", "F"):
            parts.append(self.gender)
        return ", ".join(parts)

    def packed(self) -> str:
        ev_order = ("hp", "atk", "def", "spa", "spd", "spe")
        ev_str = ",".join("" if self.evs[k] == 0 else str(self.evs[k]) for k in ev_order)
        mvs = ",".join(re.sub(r"[^A-Za-z0-9]", "", m) for m in self.moves)
        item_clean = re.sub(r"[^A-Za-z0-9]", "", self.item)
        abil_clean = re.sub(r"[^A-Za-z0-9]", "", self.ability)
        g = self.gender if self.gender in ("M", "F", "N") else ""
        sp_clean = re.sub(r"[^A-Za-z0-9]", "", self.species)
        # Showdown packed format: name|species|item|ability|moves|nature|evs|gender|ivs|shiny|level|...
        name_field = self.species.split("-")[0] if "-" in self.species else self.species
        sp_field = "" if to_id(name_field) == to_id(self.species) else sp_clean
        return f"{name_field}|{sp_field}|{item_clean}|{abil_clean}|{mvs}|{self.nature}|{ev_str}|{g}|||50|"


def load_own_team_from_export(
    team_path: Path = DEFAULT_TEAM_PATH,
    dex_path: Path = DEFAULT_DEX_PATH,
) -> tuple[list[OwnMonSpec], str]:
    """Parse a Champions Showdown export (.txt) into OwnMonSpecs + exact packed string."""
    dex = json.loads(Path(dex_path).read_text(encoding="utf-8"))
    species_dex = dex["species"]
    items_dex = dex.get("items", {})
    raw = Path(team_path).read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", raw.strip()) if b.strip()]
    specs: list[OwnMonSpec] = []

    for idx, block in enumerate(blocks[:6]):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        header = lines[0]
        item = ""
        if " @ " in header:
            left, item = header.split(" @ ", 1)
            item = item.strip()
        else:
            left = header.strip()
        gender = ""
        gm = re.search(r"\s+\(([MF])\)\s*$", left)
        if gm:
            gender = gm.group(1)
            left = left[: gm.start()].strip()
        # Handle optional nickname "Nick (Species)"
        nm = re.search(r"\(([^()]+)\)\s*$", left)
        species_name = nm.group(1).strip() if nm else left.strip()
        sp_id = to_id(species_name)
        sdata = species_dex.get(sp_id)
        if sdata is None:
            raise ValueError(f"Unknown species in {team_path}: {species_name!r}")
        canonical_species = str(sdata.get("name") or species_name)
        if not gender and sdata.get("gender"):
            gender = str(sdata["gender"])

        ability = ""
        nature = "Serious"
        evs = {k: 0 for k in ("hp", "atk", "def", "spa", "spd", "spe")}
        moves: list[str] = []
        stat_key_map = {"hp": "hp", "atk": "atk", "def": "def", "spa": "spa", "spd": "spd", "spe": "spe"}

        for ln in lines[1:]:
            low = ln.lower()
            if low.startswith("ability:"):
                ability = ln.split(":", 1)[1].strip()
            elif low.startswith("evs:"):
                for part in ln.split(":", 1)[1].split("/"):
                    m = re.match(r"\s*(\d+)\s+([A-Za-z]+)", part.strip())
                    if m:
                        k = stat_key_map.get(m.group(2).lower())
                        if k:
                            val = int(m.group(1))
                            # Convert standard Gen-9 EVs (0..252) to Champions SPs (0..32) if needed
                            evs[k] = val if val <= 32 else min(32, (val + 4) // 8)
            elif low.endswith(" nature"):
                nature = ln[:-7].strip()
            elif ln.startswith("-"):
                moves.append(ln[1:].strip())

        bs = sdata["baseStats"]
        plus, minus = _NATURE_MODS.get(nature.lower(), (None, None))
        stats: dict[str, int] = {}
        for k in ("hp", "atk", "def", "spa", "spd", "spe"):
            if k == "hp":
                stats[k] = int(bs["hp"]) + 75 + evs["hp"]
            else:
                base_val = int(bs[k]) + 20 + evs[k]
                if k == plus:
                    stats[k] = math.floor(base_val * 1.1)
                elif k == minus:
                    stats[k] = math.floor(base_val * 0.9)
                else:
                    stats[k] = base_val

        item_id = to_id(item)
        mega_species_id = resolve_mega_species_id(sp_id, item_id, species_dex, items_dex)
        can_mega = mega_species_id is not None

        specs.append(OwnMonSpec(
            slot_index=idx,
            species=canonical_species,
            species_id=sp_id,
            gender=gender,
            item=item,
            item_id=item_id,
            ability=ability,
            ability_id=to_id(ability),
            nature=nature,
            evs=evs,
            moves=moves[:4],
            move_ids=[to_id(m) for m in moves[:4]],
            stats={k: stats[k] for k in ("atk", "def", "spa", "spd", "spe")},
            max_hp=stats["hp"],
            can_mega=can_mega,
            mega_stone_id=item_id if can_mega else None,
            is_choice_item=item_id in ("choiceband", "choicespecs", "choicescarf"),
            mega_species_id=mega_species_id,
        ))

    packed = "]".join(m.packed() for m in specs)
    return specs, packed


def _base_species_family_id(species_id: str, dex: dict[str, Any] | None = None) -> str:
    sp = to_id(species_id)
    if not sp:
        return ""
    if dex is not None:
        entry = (dex.get("species") or {}).get(sp)
        if isinstance(entry, dict) and entry.get("baseSpecies"):
            return to_id(str(entry["baseSpecies"]))
    return sp


@dataclass(frozen=True)
class SwitchTeamEntry:
    """One selectable Switch Showdown export in the auto-detect roster pool."""

    team_id: str
    label: str
    path: Path
    own_specs: list[OwnMonSpec]
    packed_team: str
    species_order: tuple[str, ...]
    species_set: frozenset[str]
    base_species_set: frozenset[str]

    def reordered_for_preview(
        self,
        ally_slots: list[str] | tuple[str, ...],
        *,
        dex: dict[str, Any] | None = None,
    ) -> "SwitchTeamEntry":
        """Return a copy whose ``own_specs`` and ``packed_team`` match a clean 6/6 shuffled Team Preview order."""
        if len(ally_slots) != len(self.own_specs):
            return self
        by_id = {m.species_id: m for m in self.own_specs}
        base_to_ids: dict[str, list[str]] = {}
        for m in self.own_specs:
            base_to_ids.setdefault(_base_species_family_id(m.species_id, dex), []).append(m.species_id)

        resolved: list[str] = []
        used: set[str] = set()
        for raw in ally_slots:
            sp = to_id(raw)
            if not sp or sp == "unknown":
                return self
            cand: str | None = None
            if sp in by_id and sp not in used:
                cand = sp
            else:
                fam = _base_species_family_id(sp, dex)
                fam_cands = [cid for cid in base_to_ids.get(fam, []) if cid not in used]
                if len(fam_cands) == 1:
                    cand = fam_cands[0]
            if cand is None:
                return self
            resolved.append(cand)
            used.add(cand)

        new_order = tuple(resolved)
        if new_order == self.species_order:
            return self
        reordered_specs = [replace(by_id[sp], slot_index=idx) for idx, sp in enumerate(new_order)]
        reordered_packed = "]".join(m.packed() for m in reordered_specs)
        return SwitchTeamEntry(
            team_id=self.team_id,
            label=self.label,
            path=self.path,
            own_specs=reordered_specs,
            packed_team=reordered_packed,
            species_order=new_order,
            species_set=self.species_set,
            base_species_set=self.base_species_set,
        )

    def to_catalog_dict(self) -> dict[str, Any]:
        return {
            "team_id": self.team_id,
            "label": self.label,
            "path": str(self.path),
            "species": [m.species for m in self.own_specs],
            "species_ids": list(self.species_order),
        }


class SwitchTeamPool:
    """Pool of local Switch teams supporting Team Preview auto-detection and manual switching."""

    def __init__(self, entries: list[SwitchTeamEntry], *, active_id: str | None = None, dex: dict[str, Any] | None = None):
        if not entries:
            raise ValueError("SwitchTeamPool requires at least one team entry")
        self.entries: list[SwitchTeamEntry] = list(entries)
        self.by_id: dict[str, SwitchTeamEntry] = {e.team_id: e for e in self.entries}
        self.active_id: str = active_id if (active_id in self.by_id) else self.entries[0].team_id
        self._active_entry: SwitchTeamEntry = self.by_id[self.active_id]
        self.dex = dex

    @property
    def active(self) -> SwitchTeamEntry:
        return self._active_entry

    def set_active(self, team_id: str) -> SwitchTeamEntry:
        if team_id not in self.by_id:
            raise KeyError(f"Unknown Switch team_id: {team_id!r}")
        self.active_id = team_id
        self._active_entry = self.by_id[team_id]
        return self._active_entry

    def set_active_entry(self, entry: SwitchTeamEntry) -> SwitchTeamEntry:
        """Activate a team entry (including a preview-reordered variant of an existing pool team)."""
        if entry.team_id not in self.by_id:
            raise KeyError(f"Unknown Switch team_id: {entry.team_id!r}")
        self.active_id = entry.team_id
        self._active_entry = entry
        return self._active_entry

    def to_catalog_list(self) -> list[dict[str, Any]]:
        return [e.to_catalog_dict() for e in self.entries]

    def match_from_preview(
        self,
        ally_slots: list[str] | tuple[str, ...],
        *,
        current_team_id: str | None = None,
        vote_frames: int = 1,
    ) -> tuple[SwitchTeamEntry | None, dict[str, Any]]:
        """Match 6 observed Team Preview ally slots against the pool (fail-closed on ambiguity)."""
        cleaned = [to_id(s) for s in ally_slots]
        obs_unique: list[str] = []
        for sp in cleaned:
            if sp and sp != "unknown" and sp not in obs_unique:
                obs_unique.append(sp)
        if len(obs_unique) < 3:
            return None, {"observed": cleaned, "reason": "insufficient_species", "vote_frames": vote_frames}

        cur_id = current_team_id or self.active_id
        scored: list[tuple[float, int, int, int, SwitchTeamEntry]] = []
        for entry in self.entries:
            exact_hits = sum(1 for sp in obs_unique if sp in entry.species_set)
            base_hits = sum(
                1
                for sp in obs_unique
                if sp not in entry.species_set
                and _base_species_family_id(sp, self.dex) in entry.base_species_set
            )
            order_hits = sum(
                1
                for obs_sp, ref_sp in zip(cleaned, entry.species_order)
                if obs_sp and obs_sp != "unknown" and obs_sp == ref_sp
            )
            score = float(exact_hits) + 0.85 * float(base_hits)
            cur_pref = 1 if entry.team_id == cur_id else 0
            scored.append((score, exact_hits, order_hits, cur_pref, entry))

        scored.sort(key=lambda t: (t[0], t[1], t[2], t[3]), reverse=True)
        best_score, best_exact, best_order, _pref, best_entry = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        second_exact = scored[1][1] if len(scored) > 1 else 0
        margin = best_score - second_score

        info: dict[str, Any] = {
            "observed": cleaned,
            "best_team_id": best_entry.team_id,
            "best_score": round(best_score, 2),
            "best_exact": best_exact,
            "best_order": best_order,
            "second_score": round(second_score, 2),
            "margin": round(margin, 2),
            "vote_frames": vote_frames,
        }

        if len(self.entries) == 1:
            matched = best_score >= 3.0
        else:
            # Perfect 6/6 unique match resolves immediately (even when two teams share 5/6 species).
            perfect_unique = best_exact == 6 and second_exact < 6
            strong_match = best_exact >= 5 and margin >= 1.5
            moderate_voted = best_score >= 3.85 and margin >= 1.5 and vote_frames >= 2
            matched = perfect_unique or strong_match or moderate_voted

        if not matched:
            info["reason"] = "ambiguous_or_low_overlap"
            return None, info
        info["reason"] = "matched"
        return best_entry, info


def load_switch_team_pool(
    primary_team_path: Path = DEFAULT_TEAM_PATH,
    roster_dir: Path | None = DEFAULT_TEAM_POOL_DIR,
    dex_path: Path = DEFAULT_DEX_PATH,
    extra_team_paths: list[Path] | None = None,
) -> SwitchTeamPool:
    """Load the primary Switch team plus all valid ``*.txt`` teams in the Switch roster pool."""
    dex = json.loads(Path(dex_path).read_text(encoding="utf-8"))
    candidates: list[Path] = [Path(primary_team_path)]
    if extra_team_paths:
        candidates.extend(Path(p) for p in extra_team_paths)
    if roster_dir is not None and Path(roster_dir).is_dir():
        candidates.extend(sorted(p for p in Path(roster_dir).glob("*.txt") if p.is_file()))

    entries: list[SwitchTeamEntry] = []
    seen_paths: set[Path] = set()
    used_ids: set[str] = set()
    for p in candidates:
        rp = p.resolve()
        if rp in seen_paths or not p.is_file():
            continue
        seen_paths.add(rp)
        try:
            specs, packed = load_own_team_from_export(p, dex_path)
        except Exception:
            if p == Path(primary_team_path):
                raise
            continue
        if len(specs) < 4:
            continue
        base_id = re.sub(r"[^a-z0-9_]+", "_", p.stem.lower()).strip("_") or f"team_{len(entries) + 1}"
        tid = base_id
        suffix = 2
        while tid in used_ids:
            tid = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(tid)
        sp_order = tuple(m.species_id for m in specs)
        sp_set = frozenset(sp_order)
        base_set = frozenset(_base_species_family_id(sp, dex) for sp in sp_order)
        label = f"{p.stem} (" + " / ".join(m.species for m in specs) + ")"
        entries.append(
            SwitchTeamEntry(
                team_id=tid,
                label=label,
                path=p,
                own_specs=specs,
                packed_team=packed,
                species_order=sp_order,
                species_set=sp_set,
                base_species_set=base_set,
            )
        )
    return SwitchTeamPool(entries, active_id=entries[0].team_id, dex=dex)


def read_switch_field_banner(perc: PerceptionModule, frame: np.ndarray) -> dict[str, Any] | None:
    """Read Switch 1.3.0's top-left field-effect ticker (e.g. 'Snow 4/5', 'Aurora Veil 2/5')."""
    if not perc.ocr_enabled:
        return None
    lbl_crop = frame[32:80, 280:620]
    trn_crop = frame[32:80, 730:860]
    raw_lbl = perc._ocr_crop(lbl_crop)
    if not raw_lbl or len(raw_lbl.strip()) < 3:
        return None
    norm = re.sub(r"[^a-z ]+", " ", raw_lbl.lower()).strip()
    matched_kind: str | None = None
    matched_name: str | None = None
    best_ratio = 0.0
    for kw, kind, canon in _FIELD_KEYWORDS:
        if re.search(rf"\b{re.escape(kw)}\b", norm):
            matched_kind, matched_name, best_ratio = kind, canon, 1.0
            break
        r = difflib.SequenceMatcher(None, norm, kw).ratio()
        if r > best_ratio and r >= 0.72:
            matched_kind, matched_name, best_ratio = kind, canon, r
    if not matched_name:
        return None
    raw_trn = perc._ocr_crop(trn_crop)
    m = re.search(r"(\d)\s*/\s*(\d)", raw_trn or "")
    if not m:
        # Switch's top-left field ticker ALWAYS includes an 'X/5' turn counter;
        # requiring it prevents arena background noise from firing phantom 'SunnyDay (None/None)'.
        return None
    turns_left = int(m.group(1))
    turns_total = int(m.group(2))
    return {
        "kind": matched_kind,
        "name": matched_name,
        "turns_left": turns_left,
        "turns_total": turns_total,
        "raw": f"{raw_lbl} {raw_trn}".strip(),
    }


# Switch 1.3.0 Team Preview left-edge selection ribbon coordinates (1920x1080):
# Unselected rows have dark purple border (white_frac ~0.05); selected rows display
# a bright white ribbon (white_frac ~0.32..0.74) with bold order digits '1'..'4'.
_TP_BADGE_X = (82, 142)
_TP_BADGE_ROWS_Y: tuple[tuple[int, int], ...] = (
    (160, 265),
    (285, 390),
    (410, 515),
    (535, 640),
    (660, 765),
    (785, 890),
)


def read_switch_teampreview_selections(
    perc: PerceptionModule,
    frame: np.ndarray,
    own_specs: list[OwnMonSpec],
    *,
    tp_ally_slots: list[str] | None = None,
    count: int = 4,
) -> list[str] | None:
    """Read the user's 4 selected Pokémon (in 1-2-3-4 bring order) from Switch Team Preview.

    Returns a 4-element list of ``species_id`` ordered ``[lead_a, lead_b, back_1, back_2]``
    once all 4 cards show the bright white selection ribbon on the left edge, or ``None``
    while fewer than 4 Pokémon are selected. When ``tp_ally_slots`` matches ``own_specs``
    in a different row order than the Showdown export, row indices resolve via ``tp_ally_slots``.
    ``count`` is how many the format brings: 4 in Doubles, 3 in Singles (same ribbons and order digits).
    """
    if frame is None or frame.size == 0 or len(own_specs) < count:
        return None
    h, w = frame.shape[:2]
    sx, sy = w / 1920.0, h / 1080.0
    x1 = max(0, int(round(_TP_BADGE_X[0] * sx)))
    x2 = min(w, int(round(_TP_BADGE_X[1] * sx)))

    selected_rows: list[tuple[int, np.ndarray]] = []
    for row_idx in range(min(6, len(own_specs))):
        ry1, ry2 = _TP_BADGE_ROWS_Y[row_idx]
        y1 = max(0, int(round(ry1 * sy)))
        y2 = min(h, int(round(ry2 * sy)))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        white_frac = float((gray > 215).mean())
        if white_frac >= 0.18:
            selected_rows.append((row_idx, crop))

    if len(selected_rows) != count:
        return None

    # Read 1..4 order digits inside the 4 bright ribbons when OCR is available
    row_to_order: dict[int, int] = {}
    used_orders: set[int] = set()
    if perc.ocr_enabled:
        for row_idx, crop in selected_rows:
            raw = perc._ocr_crop(crop) or ""
            m = re.search(rf"[1-{count}]", raw)
            if m:
                digit = int(m.group(0))
                if digit not in used_orders:
                    row_to_order[row_idx] = digit
                    used_orders.add(digit)

    # If exactly 3 digits were read cleanly, deduce the 4th by elimination
    if len(row_to_order) == count - 1:
        missing_digit = next(iter(set(range(1, count + 1)) - used_orders))
        for row_idx, _ in selected_rows:
            if row_idx not in row_to_order:
                row_to_order[row_idx] = missing_digit
                break

    if len(row_to_order) == count:
        ordered_rows = [r for r, _ in sorted(row_to_order.items(), key=lambda kv: kv[1])]
    else:
        ordered_rows = [r for r, _ in selected_rows]

    own_ids = {m.species_id for m in own_specs}
    row_species = [m.species_id for m in own_specs]
    if tp_ally_slots and len(tp_ally_slots) >= len(own_specs):
        # If Team Preview saw a valid permutation (or clean distinct subset) of own_specs,
        # prefer the actual on-screen row order over the export file order.
        seen_valid = [to_id(s) for s in tp_ally_slots[: len(own_specs)]]
        valid_distinct = [s for s in seen_valid if s in own_ids]
        if len(valid_distinct) >= 4 and len(valid_distinct) == len(set(valid_distinct)):
            remaining = [m.species_id for m in own_specs if m.species_id not in set(valid_distinct)]
            rem_iter = iter(remaining)
            row_species = [
                sp if sp in own_ids else next(rem_iter, own_specs[idx].species_id)
                for idx, sp in enumerate(seen_valid)
            ]

    return [row_species[r] for r in ordered_rows]


class SwitchBattleMemory:
    """Persistent match-scoped state accumulated from Switch 1.3.0 CV observations."""

    def __init__(
        self,
        own_specs: list[OwnMonSpec],
        dex: dict[str, Any],
        *,
        active_team_id: str = "",
        active_team_label: str = "",
        active_team_path: str = "",
    ):
        self.own_specs = own_specs
        self.own_by_id = {m.species_id: m for m in own_specs}
        self.active_team_id = active_team_id
        self.active_team_label = active_team_label
        self.active_team_path = active_team_path
        self.team_auto_detected = False
        self.dex = dex
        self.move_names_by_id = {
            mid: str(m.get("name") if isinstance(m, dict) else m) for mid, m in dex.get("moves", {}).items()
        }
        self.ability_names_by_id = {
            aid: str(a.get("name") if isinstance(a, dict) else a) for aid, a in dex.get("abilities", {}).items()
        }
        self.item_names_by_id = {
            iid: str(it.get("name") if isinstance(it, dict) else it) for iid, it in dex.get("items", {}).items()
        }
        self.battle_index = 0
        self.reset_battle()

    def set_own_team(
        self,
        own_specs: list[OwnMonSpec],
        *,
        team_id: str = "",
        team_label: str = "",
        team_path: str = "",
        t_s: float = 0.0,
        reason: str = "team_preview_auto",
        auto_detected: bool = True,
    ) -> None:
        """Hot-swap our 6-Pokémon team (e.g. auto-matched on Team Preview or picked in HUD)."""
        self.own_specs = list(own_specs)
        self.own_by_id = {m.species_id: m for m in self.own_specs}
        self.active_team_id = team_id
        self.active_team_label = team_label
        self.active_team_path = team_path
        self.team_auto_detected = bool(auto_detected)
        self.own_brought = []
        self._tp_own_brought_locked = False
        self.own_hp = {m.species_id: (m.max_hp, m.max_hp) for m in self.own_specs}
        self.own_fainted = set()
        self.own_actives = []
        self.own_turns_on_field = {}
        self.own_choice_locked_move = {}
        self.own_boosts = {}
        self.own_status = {}
        self.own_trapped = {}
        self.own_encore = {}
        self.own_taunt = {}
        self.own_disable = {}
        self.own_perish = {}
        self._own_last_move = {}
        self._own_effects = {}
        self._last_opp_trapping_move = None
        self.own_protect_streak = {}
        self._own_protect_last_turn = {}
        self._own_turn_acted_protect = set()
        self._last_own_move_actor = None
        self._last_own_move_is_protect = False
        self.own_mega_used = False
        self.own_mega_species = None
        self.own_consumed_items = {}
        short = team_id or (", ".join(m.species for m in self.own_specs[:3]) + "...")
        self._add_event(t_s, "team", f"Active team -> {short} ({reason})")

    def reset_battle(self) -> None:
        self.battle_index += 1
        self.turn = 0
        self.in_battle = False
        self.battle_over = False
        self.prev_state = "UNKNOWN"
        self.tp_votes: list[list[str]] = []
        self.tp_ally_votes: list[list[str]] = []
        self.tp_ally_team: list[str] = []
        self.team_auto_detected = False
        self.enemy_team: list[str] = []
        self.own_brought: list[str] = []
        self._tp_own_brought_locked = False
        self.own_hp: dict[str, tuple[int, int]] = {m.species_id: (m.max_hp, m.max_hp) for m in self.own_specs}
        self.own_fainted: set[str] = set()
        self.opp_hp: dict[str, int] = {}
        self.opp_hp_exact: dict[str, bool] = {}
        self.opp_fainted: set[str] = set()
        self.opp_seen_in_battle: list[str] = []
        self.opp_confirmed_brought: list[str] = []
        self.own_actives: list[str] = []
        self.opp_actives: list[str] = []
        self.own_turns_on_field: dict[str, int] = {}
        self.own_choice_locked_move: dict[str, str] = {}
        self.own_boosts: dict[str, dict[str, int]] = {}
        self.opp_boosts: dict[str, dict[str, int]] = {}
        self.own_type_changes: dict[str, str] = {}
        self.opp_type_changes: dict[str, str] = {}
        self.own_status: dict[str, str] = {}
        self.opp_status: dict[str, str] = {}
        self.own_trapped: dict[str, dict[str, Any]] = {}
        # Opponent-imposed move restrictions on our actives: {species: {"move": id|None, "turn": start}}.
        self.own_encore: dict[str, dict[str, Any]] = {}
        self.own_taunt: dict[str, dict[str, Any]] = {}
        self.own_disable: dict[str, dict[str, Any]] = {}
        # Perish Song counts on the field: species -> {"count": n, "turn": turn the count was read or set}.
        self.own_perish: dict[str, dict[str, Any]] = {}
        self.opp_perish: dict[str, dict[str, Any]] = {}
        # Opponents sent out / withdrawn by battle-log lines this turn (plates are only re-read at the next menu).
        self._opp_turn_moves: dict[str, Any] = {"turn": -1, "in": set(), "out": set()}
        # Last move each of our actives used (Encore locks onto it).
        self._own_last_move: dict[str, str] = {}
        self._opp_history: dict[str, ActiveHistory] = {}
        self._own_effects: dict[str, dict[str, int]] = {}
        self._last_opp_trapping_move: tuple[str, str, int] | None = None
        self.own_protect_streak: dict[str, int] = {}
        self._own_protect_last_turn: dict[str, int] = {}
        self._own_turn_acted_protect: set[str] = set()
        self._last_own_move_actor: str | None = None
        self._last_own_move_is_protect: bool = False
        self._recent_boost_keys: deque[tuple[float, str]] = deque(maxlen=24)
        self._last_decision_t_s: float = -1e9
        self._last_active_turn_key: tuple[int, tuple[str, ...]] | None = None
        self.own_mega_used = False
        self.own_mega_species: str | None = None
        self.opp_mega_species: str | None = None
        self.weather: str | None = None
        self.terrain: str | None = None
        self.own_side_conditions: set[str] = set()
        self.opp_side_conditions: set[str] = set()
        self.trick_room = False
        self.opp_revealed_moves: dict[str, list[str]] = {}
        # Public PP evidence survives switches and faints. Multiple OCR frames of
        # the same move on the same turn count once, including nickname replays.
        self.opp_move_turns: dict[tuple[str, str], set[int]] = {}
        self.opp_revealed_ability: dict[str, str] = {}
        self.opp_revealed_item: dict[str, str] = {}
        # Assault Vest / Choice items ruled out or inferred from moves, damage and move order (never named in game).
        self.opp_item_evidence = OppItemEvidence()
        self.opp_nickname_map: dict[str, str] = {}
        self._pending_opp_sendout_nicks: list[str] = []
        self._pending_opp_nick_popups: list[tuple[float, str, str]] = []
        # Opponent log lines naming a Pokemon we could not resolve yet (an unmapped nickname); replayed for
        # boosts, status and moves once that nickname is bound (Dec 7 21:00 B3: Mothra = Volcarona).
        self._unresolved_opp_logs: list[tuple[float, int, str]] = []
        # Our held items that were used up or taken this battle: species_id -> item name.
        self.own_consumed_items: dict[str, str] = {}
        self.recent_events: deque[dict[str, Any]] = deque(maxlen=40)
        self.last_log_text = ""
        self._last_norm_log = ""
        self.last_popup_keys: set[str] = set()
        self.last_field_banner: dict[str, Any] | None = None

    def _add_event(self, t_s: float, kind: str, text: str) -> None:
        self.recent_events.append({"t": round(t_s, 1), "kind": kind, "text": text})

    def _record_opp_confirmed(self, sp: str) -> None:
        if sp and sp != "unknown":
            if sp not in self.opp_seen_in_battle:
                self.opp_seen_in_battle.append(sp)
            if sp not in self.opp_confirmed_brought and len(self.opp_confirmed_brought) < 4:
                self.opp_confirmed_brought.append(sp)

    def _ensure_brought(self, sp_id: str) -> None:
        if sp_id not in self.own_by_id:
            return
        if sp_id in self.own_brought:
            return
        if len(self.own_brought) < 4:
            self.own_brought.append(sp_id)
        elif self._tp_own_brought_locked:
            # Safety net: if the user's Switch roster order differed from the team file
            # so a real active/party mon wasn't in the preview-inferred 4, swap out an
            # unseen bench mon rather than dropping a real active mon.
            for idx in range(len(self.own_brought) - 1, -1, -1):
                cand = self.own_brought[idx]
                if cand not in self.own_actives and cand not in self.own_fainted:
                    self.own_brought[idx] = sp_id
                    break

    def update_teampreview_own_selections(self, t_s: float, selected_ids: list[str] | None) -> bool:
        """Record the user's selected Pokémon (4 in Doubles, 3 in Singles) from Switch Team Preview ribbons."""
        size = 3 if getattr(self, "battle_format", "doubles") == "singles" else 4
        if not selected_ids or len(selected_ids) != size:
            return False
        valid = [sp for sp in selected_ids if sp in self.own_by_id]
        if len(valid) != size or len(set(valid)) != size:
            return False
        changed = valid != self.own_brought
        if changed:
            self.own_brought = list(valid)
            self._tp_own_brought_locked = True
            names = [self.own_by_id[sp].species for sp in valid]
            self._add_event(
                t_s,
                "brought",
                (f"Selected 3: Lead {names[0]} | Back: {names[1]}, {names[2]}" if size == 3
                 else f"Selected 4: {names[0]} + {names[1]} | Back: {names[2]}, {names[3]}"),
            )
        return changed

    @staticmethod
    def _canon_cosmetic_species(sp: str) -> str:
        """Collapse purely cosmetic pattern/trim variants to their battle-identical base species."""
        if not sp or sp == "unknown":
            return "unknown"
        for prefix in ("vivillon", "alcremie", "florges", "furfrou", "maushold"):
            if sp.startswith(prefix) and not sp.endswith(("mega", "megax", "megay", "megaz")):
                return prefix
        return sp

    def update_teampreview_ally(self, t_s: float, ally_slots: list[str]) -> bool:
        """Record a Team Preview ally observation (6 left-column slots) with majority voting."""
        if len(ally_slots) == 6:
            self.tp_ally_votes.append([self._canon_cosmetic_species(to_id(s) or "unknown") for s in ally_slots])
        if not self.tp_ally_votes:
            return False
        voted = []
        for idx in range(6):
            counts = Counter(v[idx] for v in self.tp_ally_votes if v[idx] != "unknown")
            voted.append(counts.most_common(1)[0][0] if counts else "unknown")
        changed = voted != self.tp_ally_team
        if changed:
            self.tp_ally_team = voted
        return changed

    def update_teampreview(self, t_s: float, enemy_slots: list[str]) -> bool:
        """Record a Team Preview enemy observation; returns True if enemy team changed."""
        if self.in_battle or self.battle_over:
            # New battle started!
            self.reset_battle()
        if len(enemy_slots) == 6:
            self.tp_votes.append([self._canon_cosmetic_species(s) for s in enemy_slots])
        if not self.tp_votes:
            return False
        voted = []
        for idx in range(6):
            counts = Counter(v[idx] for v in self.tp_votes if v[idx] != "unknown")
            best, n_best = counts.most_common(1)[0] if counts else ("unknown", 0)
            cur = self.enemy_team[idx] if idx < len(self.enemy_team) else "unknown"
            # Hysteresis: a slot read that keeps flipping (Dec 8 B3: a shiny Tatsugiri read as Curly / Droopy
            # frame by frame) would re-issue the preview advice on every tie; change only on a clear lead.
            if cur != "unknown" and cur != best and counts.get(cur, 0) + TP_VOTE_SWITCH_MARGIN > n_best:
                best = cur
            voted.append(best)
        changed = voted != self.enemy_team
        if changed:
            self.enemy_team = voted
            for sp in voted:
                if sp != "unknown" and sp not in self.opp_hp:
                    self.opp_hp[sp] = 100
            self._add_event(t_s, "teampreview", "Opponent team: " + ", ".join(s.title() for s in voted))
        return changed

    def _resolve_own_slot_species(self, s: dict[str, Any], prev_actives: set[str]) -> tuple[str, str, bool]:
        """Validate/disambiguate an own active slot read using nameplate + exact Lv50 max_hp."""
        sp = str(s.get("species_id") or "unknown")
        raw_sp = str(s.get("raw_species_id") or sp)
        name_hint = str(s.get("name") or "")
        hp, mx = s.get("hp"), s.get("max_hp")

        # If max_hp was OCR'd cleanly and contradicts the guessed species (e.g. Mega Froslass
        # 17/151 misclassified as Primarina 187), recover via exact nameplate or unique max_hp!
        if mx is not None:
            mx_int = int(mx)
            sp_exp = self.own_by_id[sp].max_hp if sp in self.own_by_id else None
            if sp_exp != mx_int:
                if name_hint in self.own_by_id and self.own_by_id[name_hint].max_hp == mx_int:
                    sp = name_hint
                    if not raw_sp.startswith(sp):
                        raw_sp = sp
                else:
                    mx_matches = [m.species_id for m in self.own_specs if m.max_hp == mx_int]
                    if len(mx_matches) == 1:
                        sp = mx_matches[0]
                        if not raw_sp.startswith(sp):
                            raw_sp = sp
                    else:
                        # Contradictory max_hp with no unique recovery: reject bad read
                        return "unknown", "unknown", False

        if sp not in self.own_by_id:
            return "unknown", "unknown", False

        exp_mx = self.own_by_id[sp].max_hp
        hp_matches = hp is not None and mx is not None and int(mx) == exp_mx and 0 <= int(hp) <= exp_mx
        # Reject unverified species swaps when we already have active mons (prevents 1-frame
        # overlay/transition hallucinations like Primarina replacing Froslass when HP is None).
        if not hp_matches and sp not in prev_actives:
            if prev_actives or (len(self.own_brought) >= 4 and sp not in self.own_brought):
                return "unknown", "unknown", False
        return sp, raw_sp, hp_matches

    def update_active_slots(self, t_s: float, state: str, ocr: dict[str, Any]) -> None:
        if self.battle_over:
            return
        self.in_battle = True

        prev_actives = set(self.own_actives)
        new_own: list[str] = []
        own_parsed: list[tuple[str, str, bool, Any]] = []
        for sk in ("player_slot_a", "player_slot_b"):
            s = ocr.get(sk) or {}
            sp, raw_sp, hp_matches = self._resolve_own_slot_species(s, prev_actives)
            if sp in self.own_by_id:
                own_parsed.append((sp, raw_sp, hp_matches, s.get("hp")))
                if sp not in new_own:
                    new_own.append(sp)

        # On TURN_DECISION, a real decision frame always shows at least one ally card.
        # If zero ally cards parsed (e.g. stray transition/KO pan), never advance turn or
        # overwrite opponent actives with background hallucinations.
        if state == "TURN_DECISION" and not new_own:
            return

        turn_advanced = False
        if state == "TURN_DECISION":
            if self.turn == 0:
                self.turn = 1
                turn_advanced = True
            elif (
                self.prev_state in ("ANIMATION", "UNKNOWN", "TEAM_PREVIEW", "BATTLE_INTRO", "LOADING")
                and (t_s - self._last_decision_t_s) >= 2.5
            ):
                # Real battle animation elapsed (>=2.5s), not a <1s menu-transition fade
                self.turn += 1
                turn_advanced = True

        for sp, raw_sp, hp_matches, hp in own_parsed:
            exp_mx = self.own_by_id[sp].max_hp
            self._ensure_brought(sp)
            # Only mark Mega Evolution if raw_sp is genuinely a Mega form of THIS species
            if is_mega_form_of(raw_sp, sp, self.dex) and not self.own_mega_used:
                self.own_mega_used = True
                self.own_mega_species = raw_sp
                self._add_event(t_s, "mega", f"Detected own Mega Evolution: {raw_sp}")
            if hp_matches and hp is not None:
                self.own_hp[sp] = (int(hp), exp_mx)
                if int(hp) == 0:
                    self.own_fainted.add(sp)
                    self.own_choice_locked_move.pop(sp, None)

        if len(new_own) >= 1:
            self.own_actives = new_own
            # Track how many turns each active mon has remained on the field (gates Fake Out / First Impression!)
            # and clear Choice-item move lock whenever a mon switches off the field.
            new_set = set(new_own)
            for sp in list(self.own_turns_on_field.keys()):
                if sp not in new_set:
                    del self.own_turns_on_field[sp]
            for sp in list(self.own_choice_locked_move.keys()):
                if sp not in new_set:
                    del self.own_choice_locked_move[sp]
            for sp in list(self.own_boosts.keys()):
                if sp not in new_set:
                    del self.own_boosts[sp]
            for sp in self.own_type_changes.keys() - new_set:
                del self.own_type_changes[sp]
            for sp in list(self.own_protect_streak.keys()):
                if sp not in new_set:
                    del self.own_protect_streak[sp]
                    self._own_protect_last_turn.pop(sp, None)
            for sp in list(self.own_trapped.keys()):
                if sp not in new_set:
                    del self.own_trapped[sp]
            for sp in list(set(self.own_encore) | set(self.own_taunt) | set(self.own_disable) | set(self._own_last_move)):
                if sp not in new_set:
                    self._clear_own_move_locks(sp)
            if turn_advanced:
                self._expire_own_move_locks()
                self._own_turn_acted_protect.clear()
                self._last_own_move_is_protect = False
                for sp_k, last_t in list(self._own_protect_last_turn.items()):
                    if self.turn - last_t > 1:
                        self.own_protect_streak.pop(sp_k, None)
                        self._own_protect_last_turn.pop(sp_k, None)
                for sp_k, info in list(self.own_trapped.items()):
                    if info.get("kind") == "partial" and (self.turn - int(info.get("last_turn", self.turn))) >= 5:
                        self.own_trapped.pop(sp_k, None)
            for sp in new_own:
                if sp not in self.own_turns_on_field:
                    self.own_turns_on_field[sp] = 0
                elif turn_advanced and self.prev_state in ("ANIMATION", "UNKNOWN", "LOADING"):
                    self.own_turns_on_field[sp] += 1

        # Filter opponent slots with VGC bring-4 invariants & weak empty-slot rejection
        opp_candidates: list[tuple[int, float, int, str, str, dict[str, Any]]] = []
        for slot_i, sk in enumerate(("opp_slot_a", "opp_slot_b")):
            s = ocr.get(sk) or {}
            sp = self._canon_cosmetic_species(str(s.get("species_id") or "unknown"))
            raw_sp = str(s.get("raw_species_id") or sp)
            if sp == "unknown":
                continue
            # A fainted opponent cannot reappear active on the field
            if sp in self.opp_fainted:
                continue
            hp_src = str(s.get("hp_source") or "")
            sp_kind = str(s.get("species_confidence_kind") or "")
            sp_conf = float(s.get("species_confidence") or 0.0)
            has_name = bool(s.get("name"))
            has_pct_ocr = hp_src == "enemy_percent_ocr"
            # Reject weak flame/background guesses on empty slots (no % OCR, no nameplate, weak pHash)
            if hp_src == "enemy_bar_geometry" and not has_name and sp_kind == "phash_1_minus_distance" and sp_conf < 0.45:
                continue
            # VGC Bring-4 invariant: once 4 distinct opponents have been confirmed brought,
            # a 5th unbrought Team Preview species (e.g. Altaria in an empty slot) is impossible.
            if len(self.opp_confirmed_brought) >= 4 and sp not in self.opp_confirmed_brought:
                continue
            strong = (
                has_pct_ocr
                or has_name
                or (sp_kind == "cnn_probability" and sp_conf >= 0.70)
                or (not hp_src and not sp_kind)  # synthetic/unit-test minimal dicts
            )
            quality_rank = (1 if strong else 0) + (1 if sp in self.opp_confirmed_brought else 0)
            opp_candidates.append((quality_rank, sp_conf, slot_i, sp, raw_sp, s))

        # Cap active opponents to remaining alive brought mons (at most 4 - len(opp_fainted))
        max_opp_alive = max(0, 4 - len(self.opp_fainted))
        if len(opp_candidates) > max_opp_alive:
            # Keep the highest-quality slots, then restore left-to-right slot order
            kept = sorted(opp_candidates, key=lambda x: (-x[0], -x[1], x[2]))[:max_opp_alive]
            opp_candidates = sorted(kept, key=lambda x: x[2])

        new_opp: list[str] = []
        for quality_rank, _sp_conf, _slot_i, sp, raw_sp, s in opp_candidates:
            if sp not in new_opp:
                new_opp.append(sp)
            if quality_rank >= 1:
                self._record_opp_confirmed(sp)
            elif sp not in self.opp_seen_in_battle:
                self.opp_seen_in_battle.append(sp)
            if sp not in self.enemy_team and len(self.enemy_team) < 6:
                self.enemy_team.append(sp)
            if is_mega_form_of(raw_sp, sp, self.dex):
                self.opp_mega_species = raw_sp
            pct = s.get("hp_percent")
            if pct is not None:
                p_int = max(0, min(100, int(round(float(pct)))))
                self.opp_hp[sp] = p_int
                self.opp_hp_exact[sp] = str(s.get("hp_source") or "") != "enemy_bar_geometry"
                if p_int == 0:
                    self.opp_fainted.add(sp)
        if len(new_opp) >= 1:
            self.opp_actives = new_opp
            opp_set = set(new_opp)
            for sp in list(self.opp_boosts.keys()):
                if sp not in opp_set:
                    del self.opp_boosts[sp]
            for sp in self.opp_type_changes.keys() - opp_set:
                del self.opp_type_changes[sp]
        if state in ("TURN_DECISION", "MOVE_SELECTION", "TARGET_SELECTION", "FORCE_SWITCH"):
            self._last_decision_t_s = t_s

    def update_party_screen(self, t_s: float, party_slots: list[dict[str, Any]], party_species: dict[int, str]) -> None:
        self.in_battle = True
        self._last_decision_t_s = t_s
        for row in party_slots:
            idx = int(row["slot"])
            sp = party_species.get(idx)
            if sp and sp in self.own_by_id:
                exp_mx = self.own_by_id[sp].max_hp
                if int(row["max_hp"]) == exp_mx:
                    self._ensure_brought(sp)
                    cur = int(row["hp"])
                    self.own_hp[sp] = (cur, exp_mx)
                    if cur == 0:
                        self.own_fainted.add(sp)

    def update_field_banner(self, t_s: float, banner: dict[str, Any] | None) -> None:
        if not banner:
            return
        self.last_field_banner = banner
        kind, name = banner["kind"], banner["name"]
        if kind == "weather" and self.weather != name:
            self.weather = name
            self._add_event(t_s, "field", f"Weather: {name} ({banner.get('turns_left')}/{banner.get('turns_total')})")
        elif kind == "terrain" and self.terrain != name:
            self.terrain = name
            self._add_event(t_s, "field", f"Terrain: {name} ({banner.get('turns_left')}/{banner.get('turns_total')})")
        elif kind == "side_condition" and name not in self.own_side_conditions:
            self.own_side_conditions.add(name)
            self._add_event(t_s, "field", f"Side condition: {name}")
        elif kind == "pseudo_weather" and name == "Trick Room" and not self.trick_room:
            self.trick_room = True
            self._add_event(t_s, "field", "Trick Room active")

    def _match_move_id(self, raw_mv: str, candidate_ids: list[str] | dict[str, str]) -> str | None:
        """Match an OCR'd move token (tolerating trailing '!' -> 'l'/'1'/'i' OCR noise)."""
        mv_id = to_id(raw_mv)
        if not mv_id:
            return None
        if mv_id in candidate_ids:
            return mv_id
        # EasyOCR frequently reads trailing exclamation mark '!' as 'l', '1', or 'i'
        if len(mv_id) >= 4 and mv_id[-1] in ("l", "1", "i") and mv_id[:-1] in candidate_ids:
            return mv_id[:-1]
        # EasyOCR also swaps the words of a two-line log ("used Dancel Fiery" for "used Fiery Dance!").
        words = [to_id(w) for w in re.split(r"[^A-Za-z0-9]+", raw_mv) if sum(c.isalpha() for c in w) >= 2]
        if 2 <= len(words) <= 3:
            options = [
                [w] + ([w[:-1]] if len(w) >= 4 and w[-1] in ("l", "1", "i") else [])
                for w in words
            ]
            for perm in itertools.permutations(range(len(words))):
                for combo in itertools.product(*(options[i] for i in perm)):
                    cand = "".join(combo)
                    if cand in candidate_ids:
                        return cand
        if isinstance(candidate_ids, list):
            best, best_sc = None, 0.0
            for cid in candidate_ids:
                sc = difflib.SequenceMatcher(None, mv_id, cid).ratio()
                if sc > best_sc:
                    best, best_sc = cid, sc
            if best and best_sc >= 0.78:
                return best
        return None

    @staticmethod
    def _base_species_token(sp: str) -> str:
        """Return base display token for form IDs whose in-game log omits the suffix (e.g. indeedeef -> indeedee)."""
        for suffix in (
            "rapidstrike", "singlestrike", "droopy", "stretchy", "curly",
            "paldeacombat", "paldeablaze", "paldeaaqua", "eternal",
            "alola", "galar", "hisui", "paldea", "therian", "incarnate",
            "wellspring", "hearthflame", "cornerstone", "bloodmoon",
            "lowkey", "amped", "midnight", "dusk", "f", "m",
        ):
            if len(sp) > len(suffix) + 3 and sp.endswith(suffix):
                return sp[: -len(suffix)]
        return sp

    @classmethod
    def _species_in_text(cls, sp: str, low_text: str) -> bool:
        if sp in low_text:
            return True
        base = cls._base_species_token(sp)
        return len(base) >= 4 and base in low_text

    def _apply_boost(self, t_s: float, is_opp: bool, sp: str, stat: str, delta: int) -> bool:
        if not sp or stat not in ("atk", "def", "spa", "spd", "spe") or delta == 0:
            return False
        side_tag = "opp" if is_opp else "own"
        dedup_key = f"{side_tag}:{sp}:{stat}:{delta:+d}"
        for prev_t, prev_k in self._recent_boost_keys:
            if prev_k == dedup_key and abs(t_s - prev_t) < 5.0:
                return False
        self._recent_boost_keys.append((t_s, dedup_key))
        store = self.opp_boosts if is_opp else self.own_boosts
        d = store.setdefault(sp, {})
        new_val = max(-6, min(6, int(d.get(stat, 0)) + int(delta)))
        if new_val == 0:
            d.pop(stat, None)
        else:
            d[stat] = new_val
        self._add_event(t_s, "boost", f"{'Opp ' if is_opp else ''}{sp.title()} {stat.upper()} {delta:+d} (stage {new_val:+d})")
        return True

    def _opp_matches_text(self, sp: str, low_text: str) -> bool:
        """Match an opponent species either by species name/base token or learned nickname."""
        if self._species_in_text(sp, low_text):
            return True
        if not self.opp_nickname_map:
            return False
        norm_text = to_id(low_text)
        sp_base = self._base_species_token(sp)
        for nick, mapped_sp in self.opp_nickname_map.items():
            if (mapped_sp == sp or self._base_species_token(mapped_sp) == sp_base) and len(nick) >= 3 and nick in norm_text:
                return True
        # OCR variants of a learned nickname (plate "Firetox" vs log "Firefox", "Mothras" for "Mothra's").
        for tok in self._opposing_name_tokens(low_text):
            hit = self._resolve_opp_nickname(tok)
            if hit is not None and (hit == sp or self._base_species_token(hit) == sp_base):
                return True
        return False

    @staticmethod
    def _strip_ocr_bang(tok: str) -> str:
        """Drop a trailing '!' that EasyOCR read as 'l' / '1' / 'i' ("boratl" -> "borat")."""
        return tok[:-1] if len(tok) >= 4 and tok[-1] in ("l", "1", "i") else tok

    @classmethod
    def _nick_tokens_match(cls, a: str, b: str) -> bool:
        """True when two OCR readings name the same nickname ("boratl"/"borat", "firetox"/"firefox")."""
        if not a or not b:
            return False
        a2, b2 = cls._strip_ocr_bang(a), cls._strip_ocr_bang(b)
        if a in (b, b2) or a2 in (b, b2):
            return True
        short, long_ = sorted((a2, b2), key=len)
        if len(short) < 4:
            return False
        # A title or trainer name glued on ("mothratherankmaster", "kongljisuk") keeps the nickname as a prefix.
        return long_.startswith(short) or difflib.SequenceMatcher(None, a2, b2).ratio() >= 0.8

    @staticmethod
    def _opposing_name_tokens(text: str) -> list[str]:
        """Name tokens that follow "opposing" in a log line, possessive and OCR noise stripped."""
        out: list[str] = []
        for raw in re.findall(r"opposing\s+([a-z0-9_\-'.$`’]+)", text.lower()):
            raw = re.sub(r"['`$’]\s*s?$", "", raw)
            tok = to_id(raw)
            if tok and tok not in ("used", "the", "and"):
                out.append(tok)
        return out

    def _resolve_opp_nickname(self, tok: str) -> str | None:
        """Species bound to a learned nickname, tolerating OCR variants of the name."""
        if not tok or not self.opp_nickname_map:
            return None
        if tok in self.opp_nickname_map:
            return self.opp_nickname_map[tok]
        t2 = self._strip_ocr_bang(tok)
        if t2 in self.opp_nickname_map:
            return self.opp_nickname_map[t2]
        if len(t2) < 4:
            return None
        best, best_sc = None, 0.0
        for nick, mapped_sp in self.opp_nickname_map.items():
            if len(nick) < 4:
                continue
            sc = difflib.SequenceMatcher(None, t2, nick).ratio()
            if sc > best_sc:
                best, best_sc = mapped_sp, sc
        return best if best_sc >= 0.8 else None

    def _strict_opp_actor(self, tok: str) -> str | None:
        """Exact opponent species or learned nickname only (no fuzzy species guess)."""
        if not tok:
            return None
        t2 = self._strip_ocr_bang(tok)
        for cand in (tok, t2):
            if cand in self.opp_nickname_map:
                return self.opp_nickname_map[cand]
        pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
        for sp in pool:
            if tok in (sp, self._base_species_token(sp)) or t2 in (sp, self._base_species_token(sp)):
                return sp
        return None

    def _add_pending_sendout_nick(self, tok: str) -> None:
        """Queue an unresolved send-out name; a re-read of the same announcement is not a second Pokemon."""
        for i, prev in enumerate(self._pending_opp_sendout_nicks):
            if self._nick_tokens_match(tok, prev):
                if len(self._strip_ocr_bang(tok)) < len(self._strip_ocr_bang(prev)):
                    self._pending_opp_sendout_nicks[i] = tok
                return
        self._pending_opp_sendout_nicks.append(tok)

    def _parse_opp_move_use(self, log_text: str) -> tuple[str | None, str | None, list[str]]:
        """Species and move id from "The opposing <Mon> used <Move>!", tolerating OCR-swapped words.

        Returns ``(species, move, species_to_confirm)``; either of the first two may be None."""
        m = re.search(r"opposing\s+([A-Za-z0-9_\-'. ]+?)\s+used\s+([A-Za-z0-9\-'. ]+)", log_text, re.IGNORECASE)
        sp_match: str | None = None
        mv_match: str | None = None
        confirm: list[str] = []
        if m:
            sp_match = self._match_enemy_species(to_id(m.group(1)))
            mv_match = self._match_move_id(m.group(2), self.move_names_by_id)
            if sp_match:
                confirm.append(sp_match)
        if (sp_match is None or mv_match is None) and re.search(r"\bused\b", log_text, re.IGNORECASE):
            # "The opposing Kong High Horsepowerl used" / "The opposing used Grassy Glidel Kong"
            tail = re.split(r"opposing\s+", log_text, maxsplit=1, flags=re.IGNORECASE)[-1]
            words = [w for w in re.split(r"[^A-Za-z0-9_\-']+", tail) if sum(c.isalpha() for c in w) >= 2]
            words = [w for w in words if w.lower() not in ("used", "the")]
            for i, w in enumerate(words):
                sp_w = self._strict_opp_actor(to_id(w)) if len(to_id(w)) >= 3 else None
                if sp_w is None:
                    continue
                mv_w = self._match_move_id(" ".join(words[:i] + words[i + 1:]), self.move_names_by_id)
                if mv_w:
                    sp_match, mv_match = sp_w, mv_w
                    confirm.append(sp_w)
                    break
        return sp_match, mv_match, confirm

    def _opp_move_use(self, log_text: str) -> tuple[str, str] | None:
        """(species, move id) of an opposing "used" line, or None."""
        sp, mv, _ = self._parse_opp_move_use(log_text)
        return (sp, mv) if sp and mv else None

    def _own_move_use(self, log_text: str) -> tuple[str, str] | None:
        """(species, move id) of one of our actives' "<Mon> used <Move>!" lines, or None."""
        if "opposing" in log_text.lower():
            return None
        m_own_use = re.search(r"([A-Za-z0-9\-'. ]+?)\s+used\s+([A-Za-z0-9\-'. ]+)", log_text, re.IGNORECASE)
        if not m_own_use:
            return None
        sp_raw = to_id(m_own_use.group(1))
        actor_id = None
        for sp in self.own_actives:
            if sp == sp_raw or sp in sp_raw or self._base_species_token(sp) == sp_raw or difflib.SequenceMatcher(None, sp_raw, sp).ratio() >= 0.72:
                actor_id = sp
                break
        if not actor_id or actor_id not in self.own_by_id:
            return None
        mv_match = self._match_move_id(m_own_use.group(2), self.own_by_id[actor_id].move_ids)
        return (actor_id, mv_match) if mv_match else None

    def _note_opp_mega_from_log(self, low: str) -> None:
        """ "The opposing Golisopod has Mega Evolved into Mega Golisopod!" -> the opponent's Mega form.

        Opponent Megas were only taken from a Mega sprite, which the species reader does not always tell apart
        (Dec 10 B1: Golisopod Mega Evolved on turn 1 and the policy saw a base Golisopod all battle)."""
        if "mega evolved" not in low or self.opp_mega_species:
            return
        head = low.split("mega evolved", 1)[0]
        pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
        sp = next((s for s in pool if self._opp_matches_text(s, head)), None)
        if sp is None:
            return
        species = self.dex.get("species", {})
        tail = self._strip_ocr_bang(to_id(low.split("into", 1)[-1])) if "into" in low else ""
        suffix = tail[-1] if tail[-1:] in ("x", "y", "z") and f"{sp}mega{tail[-1]}" in species else ""
        mega_id = f"{sp}mega{suffix}"
        if mega_id in species:
            self.opp_mega_species = mega_id
            self._add_event(self._last_decision_t_s, "mega", f"Opp {species[sp].get('name', sp)} Mega Evolved")

    def _reveal_opp_move_from_log(self, log_text: str, *, only_opp: str | None = None,
                                  observed_turn: int | None = None) -> None:
        """Record "The opposing <Mon> used <Move>!" (also with OCR-swapped words) as a revealed move."""
        sp_match, mv_match, confirm = self._parse_opp_move_use(log_text)
        for sp_c in confirm:
            self._record_opp_confirmed(sp_c)
        if not (sp_match and mv_match) or (only_opp is not None and sp_match != only_opp):
            return
        mvs = self.opp_revealed_moves.setdefault(sp_match, [])
        canon_mv = self.move_names_by_id[mv_match]
        if canon_mv not in mvs and len(mvs) < 4:
            mvs.append(canon_mv)
        turn = self.turn if observed_turn is None else observed_turn
        prior_turns = self.opp_move_turns.setdefault((sp_match, canon_mv), set())
        if turn in prior_turns:
            return
        prior_turns.add(turn)
        if turn != self.turn:
            return  # Delayed nickname resolution cannot start a trap on the current turn.
        history = self._opp_history.setdefault(sp_match, ActiveHistory())
        if mv_match in PROTECT_STALL_MOVES and history.last_turn != self.turn:
            history.protect_chain = 1 + (history.protect_chain if history.last_turn == self.turn - 1 else 0)
        history.used(mv_match, self.turn)
        if mv_match in PARTIAL_TRAP_MOVES or mv_match in FULL_TRAP_MOVES:
            self._last_opp_trapping_move = (sp_match, mv_match, self.turn)

    def _remember_unresolved_opp_line(self, t_s: float, log_text: str) -> None:
        """Keep an opponent line whose Pokemon name did not resolve, to replay once its nickname is known."""
        toks = self._opposing_name_tokens(log_text)
        if not toks or all(self._match_enemy_species(tok) for tok in toks):
            return
        self._unresolved_opp_logs = [row for row in self._unresolved_opp_logs if t_s - row[0] <= 180.0][-39:]
        self._unresolved_opp_logs.append((t_s, self.turn, log_text))

    def _replay_unresolved_opp_logs(self, sp: str, aliases: set[str]) -> int:
        """Apply boosts, status and moves from earlier lines that named ``sp`` by a then-unknown nickname."""
        keep: list[tuple[float, int, str]] = []
        n = 0
        for t, turn, text in self._unresolved_opp_logs:
            toks = self._opposing_name_tokens(text)
            if not any(self._nick_tokens_match(tok, al) for tok in toks for al in aliases):
                keep.append((t, turn, text))
                continue
            n += 1
            self._parse_stat_changes_from_log(t, text, only_opp=sp)
            self._parse_status_from_log(t, text.lower(), only_opp=sp)
            self._reveal_opp_move_from_log(text, only_opp=sp, observed_turn=turn)
            if not all(self._match_enemy_species(tok) for tok in toks):
                keep.append((t, turn, text))
        self._unresolved_opp_logs = keep
        return n

    def _note_own_item_use(self, t_s: float, text: str, *, source: str) -> None:
        """Mark our held item used up ("Incineroar's Sitrus Berry", "hung on using its Focus Sash") or taken."""
        low = text.lower()
        if not low or any(k in low for k in _ITEM_MENTION_NOT_USED):
            return
        lost = any(k in low for k in _ITEM_LOST_WORDS)
        owner_text = low
        if "opposing" in low:
            # Only "<opposing mon> knocked off / stole <our mon>'s <item>" names our item in an opponent line.
            m = re.search(r"(?:knocked off|stole(?: and ate)?)\s+(the opposing\s+|opposing\s+)?(.+)$", low)
            if not lost or m is None or m.group(1):
                return
            owner_text = m.group(2)
        norm = to_id(owner_text)
        pool = list(dict.fromkeys(self.own_actives + list(self.own_brought) + [m.species_id for m in self.own_specs]))
        for sp in pool:
            spec = self.own_by_id.get(sp)
            if spec is None or not spec.item_id or not self._species_in_text(sp, norm):
                continue
            if sp in self.own_consumed_items or spec.item_id not in norm:
                continue
            if spec.item_id == "airballoon" and "popped" not in low and not lost:
                return
            if lost or is_single_use_item(spec.item_id):
                self.own_consumed_items[sp] = spec.item
                how = "lost" if lost else "used up"
                self._add_event(t_s, "item", f"{spec.species}'s {spec.item} {how} ({source})")
            return

    def _apply_opp_popup_effect(self, t_s: float, sp_m: str, val_id: str) -> None:
        self._record_opp_confirmed(sp_m)
        if val_id in self.ability_names_by_id:
            self.opp_revealed_ability[sp_m] = self.ability_names_by_id[val_id]
        elif val_id in self.item_names_by_id:
            self.opp_revealed_item[sp_m] = self.item_names_by_id[val_id]
        # Fallback triggers for stat-changing items & abilities (deduped against logs!)
        if "weaknesspolicy" in val_id:
            self.opp_revealed_item[sp_m] = "Weakness Policy"
            self._apply_boost(t_s, True, sp_m, "atk", 2)
            self._apply_boost(t_s, True, sp_m, "spa", 2)
        elif "weakarmor" in val_id:
            self.opp_revealed_ability[sp_m] = "Weak Armor"
            self._apply_boost(t_s, True, sp_m, "def", -1)
            self._apply_boost(t_s, True, sp_m, "spe", 2)
        elif "psychicseed" in val_id:
            self.opp_revealed_item[sp_m] = "Psychic Seed"
            self._apply_boost(t_s, True, sp_m, "spd", 1)
        elif "mistyseed" in val_id:
            self.opp_revealed_item[sp_m] = "Misty Seed"
            self._apply_boost(t_s, True, sp_m, "spd", 1)
        elif "grassyseed" in val_id:
            self.opp_revealed_item[sp_m] = "Grassy Seed"
            self._apply_boost(t_s, True, sp_m, "def", 1)
        elif "electricseed" in val_id:
            self.opp_revealed_item[sp_m] = "Electric Seed"
            self._apply_boost(t_s, True, sp_m, "def", 1)
        elif "adrenalineorb" in val_id:
            self.opp_revealed_item[sp_m] = "Adrenaline Orb"
            self._apply_boost(t_s, True, sp_m, "spe", 1)

    def _bind_opp_nickname(self, t_s: float, raw_nick: str, sp: str) -> None:
        if not raw_nick or not sp or sp == "unknown":
            return
        aliases = {raw_nick}
        if len(raw_nick) >= 4 and raw_nick[-1] in ("l", "1", "i"):
            aliases.add(raw_nick[:-1])
        changed = False
        for al in aliases:
            if len(al) >= 3 and self.opp_nickname_map.get(al) != sp:
                self.opp_nickname_map[al] = sp
                changed = True
        if changed:
            self._add_event(t_s, "nickname", f"Mapped opponent '{raw_nick}' -> {sp}")
            if self._unresolved_opp_logs:
                n_replayed = self._replay_unresolved_opp_logs(sp, aliases)
                if n_replayed:
                    self._add_event(t_s, "nickname", f"Applied {n_replayed} earlier log line(s) to {sp}")
        # Replay any queued popups that arrived for this nickname during send-out animation
        if self._pending_opp_nick_popups:
            remaining: list[tuple[float, str, str]] = []
            for p_t, p_nick, p_val in self._pending_opp_nick_popups:
                if p_nick in aliases or (len(p_nick) >= 4 and p_nick[:-1] in aliases):
                    self._apply_opp_popup_effect(p_t, sp, p_val)
                elif abs(t_s - p_t) <= 30.0:
                    remaining.append((p_t, p_nick, p_val))
            self._pending_opp_nick_popups = remaining

    def _parse_stat_changes_from_log(self, t_s: float, log_text: str, *, only_opp: str | None = None) -> None:
        """Apply stat stage changes; ``only_opp`` (nickname replay) restricts them to that opponent."""
        low = log_text.lower()
        if only_opp is not None and "opposing" not in low:
            return
        if "stat changes were eliminated" in low or ("haze" in low and "eliminated" in low):
            if only_opp is None:
                self.own_boosts.clear()
                self.opp_boosts.clear()
            return
        # White Herb stat restoration ("Sneasler returned its stats to normal using its White Herb!")
        if "returned its stats to normal" in low or ("white herb" in low and ("returned" in low or "restored" in low)):
            is_opp = "opposing" in low
            if is_opp:
                opp_pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
                for sp in opp_pool:
                    if only_opp is not None and sp != only_opp:
                        continue
                    if self._opp_matches_text(sp, low):
                        self.opp_revealed_item[sp] = "White Herb"
                        b = self.opp_boosts.get(sp)
                        if b:
                            for k in [st for st, val in b.items() if val < 0]:
                                b.pop(k, None)
                            if not b:
                                self.opp_boosts.pop(sp, None)
                        self._add_event(t_s, "boost", f"Opp {sp.title()} restored lowered stats (White Herb)")
            else:
                own_pool = list(dict.fromkeys(self.own_actives + [m.species_id for m in self.own_specs]))
                for sp in own_pool:
                    if self._species_in_text(sp, low):
                        b = self.own_boosts.get(sp)
                        if b:
                            for k in [st for st, val in b.items() if val < 0]:
                                b.pop(k, None)
                            if not b:
                                self.own_boosts.pop(sp, None)
                        self._add_event(t_s, "boost", f"{sp.title()} restored lowered stats (White Herb)")
                        break
            return
        # Determine direction & magnitude — supports BOTH English adverb orders
        # ("harshly fell!" on Champions Make It Rain/Draco Meteor AND "fell harshly!")
        # while tolerating EasyOCR trailing '!' -> 'l'/'1' noise ("felll", "rosel").
        delta = 0
        # OCR can move the adverb after the noisy verb ("felll harshly").
        # Normalize before magnitude detection so both readings deduplicate.
        low = re.sub(r"\b(rose|[ft]ell)[l1]\b(?=\s+(?:drastically|sharply|severely|harshly))", r"\1", low)
        if re.search(r"rose\s+drastically|drastically\s+rose[l1]?", low):
            delta = 3
        elif re.search(r"rose\s+sharply|sharply\s+rose[l1]?", low):
            delta = 2
        elif re.search(r"\brose\b|rosel\b|rose1\b", low):
            delta = 1
        elif re.search(r"[ft]ell\s+severely|severely\s+[ft]ell[l1]?", low):
            delta = -3
        elif re.search(r"[ft]ell\s+harshly|harshly\s+[ft]ell[l1]?", low):
            delta = -2
        elif re.search(r"\bfell[l1]?\b|\btell(?:[l1]\b|!)", low):
            delta = -1
        if delta == 0:
            return

        # Extract all stats mentioned (supports "Attack and Sp. Atk", "Defense and Sp. Def", etc.)
        stats: list[str] = []
        if re.search(r"\bsp\.?\s*atk\b|\bspecial\s+attack\b|\bspatk\b", low):
            stats.append("spa")
        if re.search(r"\bsp\.?\s*def\b|\bspecial\s+defense\b|\bspdef\b", low):
            stats.append("spd")
        # Match plain Attack / Defense only outside "Sp. Atk" / "Sp. Def"
        cleaned = re.sub(r"\bsp\.?\s*(?:atk|def)\b|\bspecial\s+(?:attack|defense)\b", " ", low)
        if re.search(r"\battack\b", cleaned):
            stats.append("atk")
        if re.search(r"\bdefense\b", cleaned):
            stats.append("def")
        if re.search(r"\bspeed\b", cleaned):
            stats.append("spe")
        if not stats:
            return

        is_opp = "opposing" in low
        targets: list[str] = []
        if is_opp:
            opp_pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
            for sp in opp_pool:
                if only_opp is not None and sp != only_opp:
                    continue
                if self._opp_matches_text(sp, low):
                    targets.append(sp)
        else:
            for sp in self.own_actives:
                if self._species_in_text(sp, low):
                    targets.append(sp)
        for sp in targets:
            for st_key in stats:
                self._apply_boost(t_s, is_opp, sp, st_key, delta)

    def _read_type_change(self, t_s: float, low: str) -> None:
        # Champions announces the resulting type separately from Protean.
        # Subsequent moves and a known ability alone do not establish a new type.
        match = re.search(r"\btransformed into (?:the )?([a-z]+) type[l1]?\b", low)
        if not match or match[1] not in TYPES:
            return
        actor = low[:match.start()]
        opponent = "opposing" in actor
        if opponent:
            targets = [sp for sp in self.opp_actives if self._opp_matches_text(sp, actor)]
            changes = self.opp_type_changes
        else:
            targets = [sp for sp in self.own_actives if self._species_in_text(sp, actor)]
            changes = self.own_type_changes
        if len(targets) == 1 and changes.get(targets[0]) != match[1]:
            changes[targets[0]] = match[1]
            self._add_event(t_s, "typechange", f"{'Opp ' if opponent else ''}{targets[0]} became {match[1]}")

    def update_log_and_popups(self, t_s: float, log_text: str | None, popups: list[dict[str, Any]]) -> None:
        if log_text:
            norm_log = re.sub(r"[^a-z0-9 ]+", "", log_text.lower()).strip()
            norm_log = re.sub(r"([a-z]{3,})[l1]$", r"\1", norm_log)
            is_new_log = log_text != self.last_log_text and norm_log != self._last_norm_log
            if not is_new_log and "opposing" in norm_log and "used" in norm_log:
                # The previous turn's last readable line can also be this turn's first.
                self._reveal_opp_move_from_log(log_text)
        else:
            norm_log = ""
            is_new_log = False
        if log_text and is_new_log:
            alpha_len = sum(ch.isalpha() for ch in log_text)
            if alpha_len >= 6:
                self.last_log_text = log_text
                self._last_norm_log = norm_log
                self._add_event(t_s, "log", log_text)
            low = log_text.lower()
            self._read_type_change(t_s, low)
            if "opposing" in low:
                self._note_opp_mega_from_log(low)
            if alpha_len >= 6:
                # Opponent item evidence (Assault Vest / Choice rule-outs now, engine checks at the next decision).
                self.opp_item_evidence.on_log(t_s, log_text, self)
            if "started to snow" in low or "snowing" in low:
                self.weather = "Snow"
            elif "snow stopped" in low and self.weather == "Snow":
                self.weather = None
            elif "sunlight turned harsh" in low:
                self.weather = "SunnyDay"
            elif "sunlight faded" in low and self.weather == "SunnyDay":
                self.weather = None
            elif "started to rain" in low:
                self.weather = "RainDance"
            elif "rain stopped" in low and self.weather == "RainDance":
                self.weather = None
            elif "sandstorm kicked up" in low:
                self.weather = "Sandstorm"
            elif "sandstorm subsided" in low and self.weather == "Sandstorm":
                self.weather = None
            elif "grass grew to cover" in low:
                self.terrain = "Grassy Terrain"
            elif "grass disappeared" in low and self.terrain == "Grassy Terrain":
                self.terrain = None
            elif "electric current ran" in low:
                self.terrain = "Electric Terrain"
            elif "battlefield got weird" in low:
                self.terrain = "Psychic Terrain"
            elif "mist swirled" in low:
                self.terrain = "Misty Terrain"
            elif "twisted the dimensions" in low:
                self.trick_room = True
            elif "dimensions returned to normal" in low:
                self.trick_room = False
            elif "aurora veil made" in low:
                if "opposing" in low:
                    self.opp_side_conditions.add("Aurora Veil")
                else:
                    self.own_side_conditions.add("Aurora Veil")
            elif "aurora veil wore off" in low:
                if "opposing" in low:
                    self.opp_side_conditions.discard("Aurora Veil")
                else:
                    self.own_side_conditions.discard("Aurora Veil")
            elif "reflect made" in low:
                if "opposing" in low:
                    self.opp_side_conditions.add("Reflect")
                else:
                    self.own_side_conditions.add("Reflect")
            elif "reflect wore off" in low:
                if "opposing" in low:
                    self.opp_side_conditions.discard("Reflect")
                else:
                    self.own_side_conditions.discard("Reflect")
            elif "light screen made" in low:
                if "opposing" in low:
                    self.opp_side_conditions.add("Light Screen")
                else:
                    self.own_side_conditions.add("Light Screen")
            elif "light screen wore off" in low:
                if "opposing" in low:
                    self.opp_side_conditions.discard("Light Screen")
                else:
                    self.own_side_conditions.discard("Light Screen")
            elif "tailwind blew from behind" in low:
                if "opposing" in low:
                    self.opp_side_conditions.add("Tailwind")
                else:
                    self.own_side_conditions.add("Tailwind")
            elif "tailwind petered out" in low:
                if "opposing" in low:
                    self.opp_side_conditions.discard("Tailwind")
                else:
                    self.own_side_conditions.discard("Tailwind")
            elif "mega evolved" in low or "reacting to" in low:
                if "opposing" not in low:
                    matched_mega_sp = next(
                        (
                            sp
                            for sp in self.own_actives
                            if sp in self.own_by_id
                            and (self._species_in_text(sp, low) or self._base_species_token(sp) in low)
                        ),
                        None,
                    )
                    if matched_mega_sp is None:
                        mega_actives = [
                            sp for sp in self.own_actives if sp in self.own_by_id and self.own_by_id[sp].can_mega
                        ]
                        if len(mega_actives) == 1:
                            matched_mega_sp = mega_actives[0]
                    if matched_mega_sp is not None:
                        spec = self.own_by_id[matched_mega_sp]
                        self.own_mega_used = True
                        self.own_mega_species = spec.mega_species_id or f"{matched_mega_sp}mega"

            # Clear opponent boosts & source-bound traps if opponent withdrew or pivoted out
            if "withdrew" in low or ("opposing" in low and "went back to" in low):
                opp_pool_wd = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
                for sp in opp_pool_wd:
                    if self._opp_matches_text(sp, low):
                        self.opp_boosts.pop(sp, None)
                        self.opp_type_changes.pop(sp, None)
                        self.opp_perish.pop(sp, None)
                        self._opp_history.pop(sp, None)
                        moved = self._opp_turn_field_moves()
                        moved["out"].add(sp)
                        moved["in"].discard(sp)
                        self._release_traps_from_source(sp)

            # Parse status condition changes (Sleep, Freeze, Burn, Paralysis, Poison/Toxic + cures)
            self._parse_status_from_log(t_s, low)

            # Parse trapping effects (Whirlpool, Fire Spin, Magma Storm, Sand Tomb, Mean Look, etc.)
            self._parse_trapping_from_log(t_s, low)

            # Encore / Taunt / Disable on our actives (feeds the request's disabled moves)
            self._parse_move_locks_from_log(t_s, low)

            # Perish Song counts (both sides): the policy request carries them as perish volatiles
            self._parse_perish_from_log(t_s, low)
            self._parse_public_effects(low)

            # Parse stat stage boosts/drops (Weak Armor, Weakness Policy, Intimidate, Aqua Step, etc.)
            self._parse_stat_changes_from_log(t_s, log_text)

            # Detect battle outcome ("You defeated ..." / "You lost to ...") so post-win
            # mission popups or victory screens never trigger bogus recommendations.
            if self.in_battle and re.search(r"\byou\s+(?:defeat\w*|lost|lose)\b", low):
                self.battle_over = True

            # Detect opponent send-outs ("<Trainer> sent out dumb_cat and Gholdengo!")
            m_sent = re.search(r"sent\s+out\s+(.+)", log_text, re.IGNORECASE)
            if m_sent:
                tail = m_sent.group(1)
                for chunk in re.split(r"\band\b|,", tail, flags=re.IGNORECASE):
                    clean_chunk = re.sub(r"[\-_=!|1]+$", "", chunk.strip()).strip()
                    # Strip Champions ribbon/rank titles ("Primarina the Rank Master!", OCR "Mothra the-Rank Master")
                    clean_chunk = re.sub(r"\s+the[\s\-_]+[a-z0-9' \-]+$", "", clean_chunk, flags=re.IGNORECASE).strip()
                    tok = to_id(clean_chunk)
                    if not tok:
                        continue
                    sp_m = self._match_enemy_species(tok)
                    tok_alt = tok[:-1] if (len(tok) >= 4 and tok[-1] in ("l", "1", "i")) else tok
                    if not sp_m and tok_alt != tok:
                        sp_m = self._match_enemy_species(tok_alt)
                    if sp_m:
                        self._record_opp_confirmed(sp_m)
                        if self.in_battle:
                            self._opp_turn_field_moves()["in"].add(sp_m)
                        base_m = self._base_species_token(sp_m)
                        # If matched only via fuzzy similarity (e.g. pet nickname "deedee" ~ "indeedee"),
                        # bind the nickname explicitly so future logs/faints match reliably.
                        if tok not in (sp_m, base_m) and tok_alt not in (sp_m, base_m):
                            self._bind_opp_nickname(t_s, tok, sp_m)
                    elif len(tok) >= 3:
                        self._add_pending_sendout_nick(tok)

            # Detect opponent move reveals: "The opposing <Mon> used <Move>!"
            m_opp_use = re.search(r"opposing\s+([A-Za-z0-9_\-'. ]+?)\s+used\s+([A-Za-z0-9\-'. ]+)", log_text, re.IGNORECASE)
            if m_opp_use:
                # Any subsequent opposing move ends the pending window for our own Protect's "But it failed!"
                self._last_own_move_is_protect = False
                self._reveal_opp_move_from_log(log_text)
            elif "opposing" in low and re.search(r"\bused\b", low):
                # OCR word swap ("The opposing Kong High Horsepowerl used")
                self._reveal_opp_move_from_log(log_text)
            elif "opposing" not in low:
                # Detect own move usage for Choice lock AND consecutive Protect stall tracking!
                own_use = self._own_move_use(log_text)
                if own_use:
                    actor_id, mv_match = own_use
                    spec = self.own_by_id[actor_id]
                    if spec.is_choice_item and self.own_choice_locked_move.get(actor_id) != mv_match:
                        self.own_choice_locked_move[actor_id] = mv_match
                        mv_disp = self.move_names_by_id.get(mv_match, mv_match)
                        self._add_event(t_s, "choice", f"{spec.species} Choice-locked on {mv_disp}")
                    self._last_own_move_actor = actor_id
                    self._own_last_move[actor_id] = mv_match
                    if mv_match in PROTECT_STALL_MOVES:
                        self._last_own_move_is_protect = True
                        if actor_id not in self._own_turn_acted_protect:
                            self.own_protect_streak[actor_id] = self.own_protect_streak.get(actor_id, 0) + 1
                            self._own_protect_last_turn[actor_id] = self.turn
                            self._own_turn_acted_protect.add(actor_id)
                    else:
                        self._last_own_move_is_protect = False
                        self.own_protect_streak[actor_id] = 0
                        self._own_protect_last_turn.pop(actor_id, None)
                if "protected itself" in low:
                    for sp in self.own_actives:
                        if self._species_in_text(sp, low):
                            self._last_own_move_actor = sp
                            # Once Protect succeeds, a later opponent "But it failed!" must not reset our streak.
                            self._last_own_move_is_protect = False
                            if sp not in self._own_turn_acted_protect:
                                self.own_protect_streak[sp] = self.own_protect_streak.get(sp, 0) + 1
                                self._own_protect_last_turn[sp] = self.turn
                                self._own_turn_acted_protect.add(sp)
                            break
                if "but it failed" in low and self._last_own_move_is_protect and self._last_own_move_actor:
                    self.own_protect_streak[self._last_own_move_actor] = 0
                    self._own_protect_last_turn.pop(self._last_own_move_actor, None)
                    self._last_own_move_is_protect = False
                if any(tok in low for tok in ("flinched", "fast asleep", "is frozen solid", "can't move", "cant move")):
                    for sp in self.own_actives:
                        if self._species_in_text(sp, low):
                            self.own_protect_streak[sp] = 0
                            self._own_protect_last_turn.pop(sp, None)
                            if self._last_own_move_actor == sp:
                                self._last_own_move_is_protect = False
                            break

            # Detect faints: "<Mon> fainted!" (supports base names, nicknames & EasyOCR "tainted" typo!)
            if re.search(r"\b[ft]ainted", low):
                is_opp = "opposing" in low
                if is_opp:
                    opp_pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
                    for sp in opp_pool:
                        if self._opp_matches_text(sp, low):
                            self.opp_fainted.add(sp)
                            self.opp_hp[sp] = 0
                            self.opp_boosts.pop(sp, None)
                            self.opp_type_changes.pop(sp, None)
                            self.opp_status.pop(sp, None)
                            self.opp_perish.pop(sp, None)
                            self._opp_history.pop(sp, None)
                            self._release_traps_from_source(sp)
                            self._record_opp_confirmed(sp)
                            if sp in self.opp_actives:
                                self.opp_actives = [x for x in self.opp_actives if x != sp]
                            break
                else:
                    for sp in self.own_actives:
                        if self._species_in_text(sp, low):
                            self.own_fainted.add(sp)
                            self.own_hp[sp] = (0, self.own_by_id[sp].max_hp)
                            self.own_choice_locked_move.pop(sp, None)
                            self.own_boosts.pop(sp, None)
                            self.own_type_changes.pop(sp, None)
                            self.own_status.pop(sp, None)
                            self.own_trapped.pop(sp, None)
                            self._clear_own_move_locks(sp)
                            self.own_protect_streak.pop(sp, None)
                            self._own_protect_last_turn.pop(sp, None)

            # Our berries / Focus Sash / White Herb used up, or our item knocked off or stolen.
            self._note_own_item_use(t_s, log_text, source="log")
            # An opponent named by a nickname we have not mapped yet: replay this line once it is mapped.
            if "opposing" in low:
                self._remember_unresolved_opp_line(t_s, log_text)

        for pop in popups:
            pkey = str(pop.get("key") or pop.get("text") or "")
            if not pkey or pkey in self.last_popup_keys:
                continue
            txt = str(pop.get("text") or "")
            low = txt.lower()
            # Filter out transient menu-fade OCR artifacts (e.g. "Battle Info/Into Blizzard 18", "1", "T")
            if sum(ch.isalpha() for ch in txt) < 4 or "battle info" in low or "battle into" in low or "move info" in low:
                continue
            self.last_popup_keys.add(pkey)
            self._add_event(t_s, "popup", txt)
            is_opp = bool(pop.get("is_opponent"))
            self.opp_item_evidence.on_popup(t_s, txt, is_opp, self)
            # Detect own Mega ability popups -> marks Mega Evolution used!
            if not is_opp and "froslass" in low and "snow warning" in low and "froslass" in self.own_by_id:
                self.own_mega_used = True
                self.own_mega_species = self.own_by_id["froslass"].mega_species_id or "froslassmega"
                self.weather = "Snow"
            elif not is_opp and "floette" in low and "fairy aura" in low and "floetteeternal" in self.own_by_id:
                self.own_mega_used = True
                self.own_mega_species = self.own_by_id["floetteeternal"].mega_species_id or "floettemega"
            elif "grassy surge" in low:
                self.terrain = "Grassy Terrain"
            elif "psychic surge" in low:
                self.terrain = "Psychic Terrain"
            elif "electric surge" in low:
                self.terrain = "Electric Terrain"
            elif "misty surge" in low:
                self.terrain = "Misty Terrain"
            elif "drought" in low:
                self.weather = "SunnyDay"
            elif "drizzle" in low:
                self.weather = "RainDance"
            elif "sand stream" in low:
                self.weather = "Sandstorm"
            elif "snow warning" in low:
                self.weather = "Snow"

            if not is_opp:
                # Left banner = our Pokemon ("Incineroar's Sitrus Berry"): a one-use item is now gone.
                self._note_own_item_use(t_s, txt, source="popup")

            if is_opp:
                # Parse "<Species/Nickname>'s <Ability/Item>" (supports underscores & EasyOCR '$ / 5 noise)
                m_pop = re.match(r"([A-Za-z0-9_\-'. ]+?)'?\s*[s$5]\s+(.+)", txt, re.IGNORECASE)
                if m_pop:
                    nick_id = to_id(m_pop.group(1))
                    sp_m = self._match_enemy_species(nick_id)
                    raw_val = re.sub(r"[\d=]+$", "", m_pop.group(2)).strip()
                    val_id = to_id(raw_val)
                    if sp_m:
                        self._apply_opp_popup_effect(t_s, sp_m, val_id)
                    elif len(nick_id) >= 3 and val_id:
                        self._pending_opp_nick_popups.append((t_s, nick_id, val_id))

    def _parse_status_from_log(self, t_s: float, low: str, *, only_opp: str | None = None) -> None:
        """Track major non-volatile status conditions (slp/frz/brn/par/psn/tox) and cures from battle logs."""
        if only_opp is not None and "opposing" not in low:
            return
        new_st: str | None = None
        cure_st: str | None = None
        if "fell asleep" in low or "is fast asleep" in low:
            new_st = "slp"
        elif "woke up" in low:
            cure_st = "slp"
        elif "frozen solid" in low:
            new_st = "frz"
        elif "thawed out" in low:
            cure_st = "frz"
        elif "was burned" in low or "hurt by its burn" in low:
            new_st = "brn"
        elif "is paralyzed" in low or "paralyzed" in low:
            new_st = "par"
        elif "badly poisoned" in low:
            new_st = "tox"
        elif "was poisoned" in low or "hurt by poison" in low:
            new_st = "psn"
        elif "cured of its" in low or "recovered from its" in low:
            cure_st = "any"
        if new_st is None and cure_st is None:
            return
        is_opp = "opposing" in low
        if is_opp:
            pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
            for sp in pool:
                if only_opp is not None and sp != only_opp:
                    continue
                if self._opp_matches_text(sp, low):
                    if cure_st is not None:
                        if cure_st == "any" or self.opp_status.get(sp) == cure_st:
                            self.opp_status.pop(sp, None)
                    elif new_st is not None:
                        if not (new_st == "psn" and self.opp_status.get(sp) == "tox"):
                            self.opp_status[sp] = new_st
                    break
        else:
            for sp in self.own_actives:
                if self._species_in_text(sp, low):
                    if cure_st is not None:
                        if cure_st == "any" or self.own_status.get(sp) == cure_st:
                            self.own_status.pop(sp, None)
                    elif new_st is not None:
                        if not (new_st == "psn" and self.own_status.get(sp) == "tox"):
                            self.own_status[sp] = new_st
                    break

    def _release_traps_from_source(self, opp_sp: str) -> None:
        """Clear any own trapping effects bound to ``opp_sp`` when that trapper faints or switches out."""
        for own_sp, info in list(self.own_trapped.items()):
            if info.get("source") == opp_sp:
                self.own_trapped.pop(own_sp, None)

    def _own_is_ghost(self, sp: str) -> bool:
        """Ghost-type Pokémon cannot be trapped by trapping moves/abilities (Gen 6+ / Champions)."""
        if sp in self.own_type_changes:
            return self.own_type_changes[sp] == "ghost"
        entry = self.dex.get("species", {}).get(sp) or {}
        if is_mega_form_of(self.own_mega_species, sp, self.dex) and self.own_mega_species:
            entry = self.dex.get("species", {}).get(self.own_mega_species) or entry
        types = entry.get("types") or []
        return any(str(t).lower() == "ghost" for t in types)

    def _parse_trapping_from_log(self, t_s: float, low: str) -> None:
        """Track partial-trapping (Whirlpool, Fire Spin, Magma Storm, etc.) & full-trapping on own actives."""
        if "opposing" in low:
            return
        # 1) Freed from trap ("Rillaboom was freed from Whirlpool!")
        if "freed from" in low:
            for sp in list(self.own_trapped.keys()):
                if self._species_in_text(sp, low):
                    self.own_trapped.pop(sp, None)
                    disp = self.own_by_id[sp].species if sp in self.own_by_id else sp.title()
                    self._add_event(t_s, "trap", f"{disp} freed from trap")
            return

        trap_mv: str | None = None
        trap_kind: str = "partial"
        if "trapped in the fiery vortex" in low or "hurt by fire spin" in low:
            trap_mv = "firespin"
        elif "trapped in the vortex" in low or "hurt by whirlpool" in low:
            trap_mv = "whirlpool"
        elif "swirling magma" in low or "hurt by magma storm" in low:
            trap_mv = "magmastorm"
        elif "by sand tomb" in low or "hurt by sand tomb" in low:
            trap_mv = "sandtomb"
        elif "infestation" in low:
            trap_mv = "infestation"
        elif "was wrapped by" in low or "hurt by wrap" in low:
            trap_mv = "wrap"
        elif "was squeezed by" in low or "hurt by bind" in low:
            trap_mv = "bind"
        elif "hurt by clamp" in low or "clamped" in low:
            trap_mv = "clamp"
        elif "snap trap" in low:
            trap_mv = "snaptrap"
        elif "thunder cage" in low:
            trap_mv = "thundercage"
        elif "can no longer escape" in low:
            trap_mv = "trapped"
            trap_kind = "full"

        if trap_mv is None:
            return

        for sp in self.own_actives:
            if not self._species_in_text(sp, low):
                continue
            if self._own_is_ghost(sp):
                break
            src: str | None = None
            resolved_mv = trap_mv
            if self._last_opp_trapping_move is not None:
                l_sp, l_mv, l_turn = self._last_opp_trapping_move
                if abs(self.turn - l_turn) <= 1 and (trap_mv == "trapped" or l_mv == trap_mv):
                    resolved_mv = l_mv
                    if l_mv in SOURCE_BOUND_TRAP_MOVES:
                        src = l_sp
            if src is None and resolved_mv in SOURCE_BOUND_TRAP_MOVES:
                mv_name = self.move_names_by_id.get(resolved_mv, resolved_mv).lower()
                holders = [
                    osp for osp in self.opp_actives
                    if any(to_id(m) == resolved_mv or m.lower() == mv_name for m in self.opp_revealed_moves.get(osp, []))
                ]
                if len(holders) == 1:
                    src = holders[0]
            prev = self.own_trapped.get(sp)
            if prev is not None and src is None and prev.get("source"):
                src = prev["source"]
            self.own_trapped[sp] = {
                "move": resolved_mv,
                "move_name": self.move_names_by_id.get(resolved_mv, resolved_mv.title()),
                "source": src,
                "turn": prev["turn"] if prev is not None else self.turn,
                "last_turn": self.turn,
                "kind": trap_kind,
            }
            if prev is None:
                disp = self.own_by_id[sp].species if sp in self.own_by_id else sp.title()
                mv_disp = self.own_trapped[sp]["move_name"]
                self._add_event(t_s, "trap", f"{disp} trapped by {mv_disp}" + (f" (from {src})" if src else ""))
            break

    def _parse_perish_from_log(self, t_s: float, low: str) -> None:
        """Perish Song: "All Pokemon that heard the song will faint in three turns!" and, at each turn end,
        "<Mon>'s perish count fell to N!" (OCR: "count fellto 31 perish", "perish count tell to 0!").

        Dec 10 B3: Gengar's Perish Song took Registeel and Raichu at the end of turn 4 while the advice kept
        boosting Registeel; the request carried no perish counts."""
        if "heard the song" in low or "faint in three turns" in low:
            # Soundproof Pokemon do not hear it; an opponent that may have Soundproof stays unknown until its line.
            for sp in list(self.own_actives):
                if sp in self.own_by_id and sp not in self.own_fainted and self.own_by_id[sp].ability_id != "soundproof":
                    self.own_perish.setdefault(sp, {"count": 3, "turn": self.turn, "assumed": True})
            moved = self._opp_turn_field_moves()
            for sp in (set(self.opp_actives) - moved["out"]) | moved["in"]:
                abil = (self.dex.get("species", {}).get(sp) or {}).get("abilities") or []
                abil_ids = {to_id(str(a)) for a in (abil.values() if isinstance(abil, dict) else abil)}
                if self.opp_revealed_ability.get(sp):
                    abil_ids = {to_id(self.opp_revealed_ability[sp])}
                if sp and sp != "unknown" and sp not in self.opp_fainted and "soundproof" not in abil_ids:
                    self.opp_perish.setdefault(sp, {"count": 3, "turn": self.turn, "assumed": True})
            self._add_event(t_s, "perish", "Perish Song: everyone on the field faints in 3 turns")
            return
        if "count" not in low or not ("perish" in low or "fell" in low or "tell" in low):
            return
        m = re.search(r"\bto\s*([0-3])", low.split("count", 1)[-1])
        if not m:
            return
        n = int(m.group(1))
        if "opposing" in low:
            pool = list(dict.fromkeys([s for s in self.opp_actives if s] + [s for s in self.enemy_team if s != "unknown"]))
            sp = next((s for s in pool if self._opp_matches_text(s, low)), None)
            store, side = self.opp_perish, "Opp "
        else:
            norm = to_id(low)
            sp = next((s for s in self.own_actives if s in self.own_by_id and self._species_in_text(s, norm)), None)
            store, side = self.own_perish, ""
        if sp is None:
            return
        prev = store.get(sp)
        if prev is None or prev.get("count") != n or prev.get("assumed"):
            store[sp] = {"count": n, "turn": self.turn}
            name = self.own_by_id[sp].species if sp in self.own_by_id and not side else sp.title()
            self._add_event(t_s, "perish", f"{side}{name} perish count {n}")

    def _opp_turn_field_moves(self) -> dict[str, Any]:
        """This turn's opponent send-outs ("in") and withdrawals ("out") read from the battle log."""
        if self._opp_turn_moves.get("turn") != self.turn:
            self._opp_turn_moves = {"turn": self.turn, "in": set(), "out": set()}
        return self._opp_turn_moves

    def perish_count(self, sp: str, *, is_opp: bool) -> int | None:
        """Perish count at the current decision, or None.

        A count read during turn T holds from turn T+1; when the next turn-end line was not read, the count is
        carried down by the turns that passed (never below 1 for a Pokemon still standing)."""
        info = (self.opp_perish if is_opp else self.own_perish).get(sp)
        if not info:
            return None
        passed = max(0, int(self.turn) - 1 - int(info.get("turn", self.turn)))
        return max(1, min(3, int(info.get("count", 3)) - passed))

    def _parse_public_effects(self, low: str) -> None:
        if "opposing" in low and any(word in low for word in ("encore", "disabled", "taunt")):
            sp = next((s for s in self.opp_actives if s and self._opp_matches_text(s, low)), None)
            if sp:
                state = self._opp_history.setdefault(sp, ActiveHistory())
                if re.search(r"ended\s+its\s+encore|encore\s+ended", low):
                    state.effects.pop("encore", None)
                    state.encored = ""
                elif re.search(r"must\s+do\s+an\s+encore|received\s+an\s+encore", low):
                    if "encore" not in state.effects:
                        state.effects["encore"] = self.turn
                        state.encored = state.last
                elif "no longer disabled" in low:
                    state.effects.pop("disable", None)
                    state.disabled = ""
                elif match := re.search(r"(?:'s|s)\s+([a-z][a-z0-9\-' ]*?)\s+(?:was|is)\s+disabled", low):
                    state.effects.setdefault("disable", self.turn)
                    state.disabled = self._match_move_id(match.group(1), self.move_names_by_id) or ""
                elif "shook off the taunt" in low or "taunt wore off" in low:
                    state.effects.pop("taunt", None)
                elif "fell for the taunt" in low or "after the taunt" in low:
                    state.effects.setdefault("taunt", self.turn)
        for effect, start, end in (
            ("substitute", "put in a substitute", "substitute faded"),
            ("yawn", "grew drowsy", "fell asleep"),
            ("confusion", "became confused", "snapped out of"),
            ("leechseed", "was seeded", "was freed from leech seed"),
            ("torment", "was subjected to torment", "torment wore off"),
        ):
            if start not in low and end not in low:
                continue
            opposing = "opposing" in low
            active = self.opp_actives if opposing else self.own_actives
            matches = self._opp_matches_text if opposing else self._species_in_text
            sp = next((name for name in active if name and matches(name, low)), None)
            if sp:
                effects = (self._opp_history.setdefault(sp, ActiveHistory()).effects if opposing
                           else self._own_effects.setdefault(sp, {}))
                if start in low:
                    effects[effect] = self.turn
                else:
                    effects.pop(effect, None)

    def public_status(self, own, foes):
        """Use observed history. Synthetic reveal lines can be in arbitrary move order."""
        status = PublicStatus()
        status.turn = self.turn
        for slot, spec in zip("ab", own):
            if spec is None:
                continue
            sp = spec.species_id
            state = status.slots["p1" + slot]
            state.last = self._own_last_move.get(sp, "")
            state.protect_chain = self.own_protect_streak.get(sp, 0)
            state.perish = self.perish_count(sp, is_opp=False) or 0
            state.effects.update(self._own_effects.get(sp, {}))
            for name, locks in (("encore", self.own_encore), ("disable", self.own_disable), ("taunt", self.own_taunt)):
                if sp in locks:
                    state.effects[name] = locks[sp]["turn"]
            state.encored = self.own_encore.get(sp, {}).get("move") or ""
            state.disabled = self.own_disable.get(sp, {}).get("move") or ""
        for slot, sp in zip("ab", foes):
            if sp:
                source = self._opp_history.get(sp, ActiveHistory())
                state = status.slots["p2" + slot]
                state.last = source.last
                state.encored, state.disabled = source.encored, source.disabled
                if source.last_turn >= self.turn - 1:
                    state.protect_chain = source.protect_chain
                state.effects.update(source.effects)
                state.perish = self.perish_count(sp, is_opp=True) or 0
        return status

    def _clear_own_move_locks(self, sp: str) -> None:
        """Encore, Taunt and Disable end when the Pokemon leaves the field or faints."""
        self.own_encore.pop(sp, None)
        self.own_taunt.pop(sp, None)
        self.own_disable.pop(sp, None)
        self.own_perish.pop(sp, None)
        self._own_last_move.pop(sp, None)
        self._own_effects.pop(sp, None)

    def _expire_own_move_locks(self) -> None:
        """Fallback expiry by turn count, for when the end line was not read."""
        for state in self._opp_history.values():
            for effect, turns in (("encore", ENCORE_FALLBACK_TURNS), ("taunt", TAUNT_FALLBACK_TURNS),
                                  ("disable", DISABLE_FALLBACK_TURNS)):
                if self.turn - state.effects.get(effect, self.turn) >= turns:
                    state.effects.pop(effect)
                    if effect == "encore":
                        state.encored = ""
                    elif effect == "disable":
                        state.disabled = ""
        for store, turns in (
            (self.own_encore, ENCORE_FALLBACK_TURNS),
            (self.own_taunt, TAUNT_FALLBACK_TURNS),
            (self.own_disable, DISABLE_FALLBACK_TURNS),
        ):
            for sp, info in list(store.items()):
                if self.turn - int(info.get("turn", self.turn)) >= turns:
                    store.pop(sp, None)

    def own_move_locked_out(self, sp: str, move_id: str) -> bool:
        """True when Encore, Taunt or Disable stops our active ``sp`` from selecting ``move_id``."""
        enc = self.own_encore.get(sp)
        if enc is not None and enc.get("move") and move_id != enc["move"]:
            return True
        if sp in self.own_taunt:
            if str((self.dex.get("moves", {}).get(move_id) or {}).get("category") or "") == "Status":
                return True
        dis = self.own_disable.get(sp)
        return bool(dis is not None and dis.get("move") == move_id)

    def _parse_move_locks_from_log(self, t_s: float, low: str) -> None:
        """Encore / Taunt / Disable on our actives (Dec 8 23:25 B5: Whimsicott Encored Raichu into Fake Out and
        Registeel into Protect, and the advisor kept recommending moves the game would not let us pick)."""
        if "opposing" in low:
            return
        sp = next((s for s in self.own_actives if self._species_in_text(s, low)), None)
        if sp is None:
            return
        spec = self.own_by_id.get(sp)
        disp = spec.species if spec else sp.title()

        def _mv_name(mv: str | None) -> str:
            return self.move_names_by_id.get(mv, mv.title()) if mv else "?"

        if re.search(r"ended\s+its\s+encore|encore\s+ended", low):
            if self.own_encore.pop(sp, None) is not None:
                self._add_event(t_s, "lock", f"{disp}'s Encore ended")
            return
        if re.search(r"must\s+do\s+an\s+encore|received\s+an\s+encore", low):
            if sp not in self.own_encore:
                mv = self._own_last_move.get(sp)
                self.own_encore[sp] = {"move": mv, "turn": self.turn}
                self._add_event(t_s, "lock", f"{disp} Encored into {_mv_name(mv)}")
            return
        # Shown when a locked-out move is chosen ("Raichu can only use Protect!", OCR "can oly use").
        m_only = re.search(r"can\s+o\w{0,2}ly\s+use\s+(.+)", low)
        if m_only and spec is not None:
            mv = self._match_move_id(m_only.group(1), spec.move_ids)
            if mv and not (spec.is_choice_item and self.own_choice_locked_move.get(sp) == mv):
                cur = self.own_encore.get(sp)
                if cur is None or cur.get("move") != mv:
                    self.own_encore[sp] = {"move": mv, "turn": cur["turn"] if cur else self.turn}
                    self._add_event(t_s, "lock", f"{disp} Encored into {_mv_name(mv)}")
            return
        if "shook off the taunt" in low or "taunt wore off" in low:
            if self.own_taunt.pop(sp, None) is not None:
                self._add_event(t_s, "lock", f"{disp}'s Taunt ended")
            return
        if "fell for the taunt" in low or "after the taunt" in low:
            if sp not in self.own_taunt:
                self.own_taunt[sp] = {"turn": self.turn}
                self._add_event(t_s, "lock", f"{disp} Taunted (status moves blocked)")
            return
        if "no longer disabled" in low:
            if self.own_disable.pop(sp, None) is not None:
                self._add_event(t_s, "lock", f"{disp}'s Disable ended")
            return
        m_dis = re.search(r"(?:'s|s)\s+([a-z][a-z0-9\-' ]*?)\s+(?:was|is)\s+disabled", low)
        if m_dis and spec is not None:
            mv = self._match_move_id(m_dis.group(1), spec.move_ids)
            if mv and (self.own_disable.get(sp) or {}).get("move") != mv:
                self.own_disable[sp] = {"move": mv, "turn": self.turn}
                self._add_event(t_s, "lock", f"{disp}'s {_mv_name(mv)} disabled")

    def _match_enemy_species(self, raw_id: str) -> str | None:
        if raw_id in self.opp_nickname_map:
            return self.opp_nickname_map[raw_id]
        if len(raw_id) >= 4 and raw_id[-1] in ("l", "1", "i") and raw_id[:-1] in self.opp_nickname_map:
            return self.opp_nickname_map[raw_id[:-1]]
        pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
        if raw_id in pool:
            return raw_id
        for sp in pool:
            if self._base_species_token(sp) == raw_id:
                return sp
        nick_sp = self._resolve_opp_nickname(raw_id)
        if nick_sp is not None:
            return nick_sp
        best, best_sc = None, 0.0
        for sp in pool:
            sc = max(
                difflib.SequenceMatcher(None, raw_id, sp).ratio(),
                difflib.SequenceMatcher(None, raw_id, self._base_species_token(sp)).ratio(),
            )
            if sc > best_sc:
                best, best_sc = sp, sc
        return best if best_sc >= 0.65 else None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "battle_index": self.battle_index,
            "turn": self.turn,
            "in_battle": self.in_battle,
            "active_team_id": self.active_team_id,
            "active_team_label": self.active_team_label,
            "active_team_path": self.active_team_path,
            "team_auto_detected": self.team_auto_detected,
            "own_actives": [
                {
                    "species_id": sp,
                    "species": self.own_by_id[sp].species if sp in self.own_by_id else sp.title(),
                    "hp": self.own_hp.get(sp, (0, 0))[0],
                    "max_hp": self.own_hp.get(sp, (0, 0))[1],
                    "mega": is_mega_form_of(self.own_mega_species, sp, self.dex),
                    "item": self.own_by_id[sp].item if (sp in self.own_by_id and sp not in self.own_consumed_items) else "",
                    "item_consumed": self.own_consumed_items.get(sp),
                    "choice_locked_move": self.own_choice_locked_move.get(sp),
                    "boosts": dict(self.own_boosts.get(sp, {})),
                    "type_change": self.own_type_changes.get(sp),
                    "status": self.own_status.get(sp),
                    "trapped": dict(self.own_trapped[sp]) if sp in self.own_trapped else None,
                    "encore_move": (
                        self.move_names_by_id.get(self.own_encore[sp].get("move") or "", "?")
                        if sp in self.own_encore else None
                    ),
                    "taunted": sp in self.own_taunt,
                    "disabled_move": (
                        self.move_names_by_id.get(self.own_disable[sp].get("move") or "", "?")
                        if sp in self.own_disable else None
                    ),
                    "protect_streak": int(self.own_protect_streak.get(sp, 0)),
                    "perish_count": self.perish_count(sp, is_opp=False),
                    "moves": self.own_by_id[sp].moves if sp in self.own_by_id else [],
                }
                for sp in self.own_actives
            ],
            "own_bench": [
                {
                    "species_id": sp,
                    "species": self.own_by_id[sp].species,
                    "hp": self.own_hp.get(sp, (0, 0))[0],
                    "max_hp": self.own_hp.get(sp, (0, 0))[1],
                    "fainted": sp in self.own_fainted,
                }
                for sp in self.own_brought
                if sp not in self.own_actives
            ],
            "opp_actives": [
                {
                    "species_id": sp,
                    "species": self.dex["species"].get(sp, {}).get("name", sp.title()),
                    "hp_pct": self.opp_hp.get(sp, 100),
                    "ability": self.opp_revealed_ability.get(sp),
                    "item": self.opp_revealed_item.get(sp),
                    **self.opp_item_evidence.public_for(sp, self.move_names_by_id),
                    "boosts": dict(self.opp_boosts.get(sp, {})),
                    "type_change": self.opp_type_changes.get(sp),
                    "status": self.opp_status.get(sp),
                    "perish_count": self.perish_count(sp, is_opp=True),
                    "moves": self.opp_revealed_moves.get(sp, []),
                }
                for sp in self.opp_actives
            ],
            "enemy_team": [
                {
                    "species_id": sp,
                    "species": self.dex["species"].get(sp, {}).get("name", sp.title()) if sp != "unknown" else "Unknown",
                    "hp_pct": self.opp_hp.get(sp, 100) if sp != "unknown" else None,
                    "fainted": sp in self.opp_fainted,
                    "ability": self.opp_revealed_ability.get(sp),
                    "item": self.opp_revealed_item.get(sp),
                    **(self.opp_item_evidence.public_for(sp, self.move_names_by_id) if sp != "unknown" else {}),
                    "boosts": dict(self.opp_boosts.get(sp, {})),
                    "status": self.opp_status.get(sp),
                    "moves": self.opp_revealed_moves.get(sp, []),
                }
                for sp in self.enemy_team
            ],
            "own_mega_used": self.own_mega_used,
            "weather": self.weather,
            "terrain": self.terrain,
            "own_side_conditions": sorted(self.own_side_conditions),
            "opp_side_conditions": sorted(self.opp_side_conditions),
            "trick_room": self.trick_room,
            "recent_events": list(self.recent_events)[-15:],
        }


class SwitchPolicyAdvisor:
    """Native pikapro 0.3.0 + NativeSlotPolicyV2 Top-K recommendation engine."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        dex_path: Path = DEFAULT_DEX_PATH,
        device: str = "cpu",
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.dex = json.loads(Path(dex_path).read_text(encoding="utf-8"))
        self.device = device
        self.ckpt_sha256 = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()

        self._use_native_pikapro = False
        self._pk = None
        try:
            self._pk = load_pikapro()
            from pikapro.rl import ChannelSession, action_table  # noqa: F401

            self._use_native_pikapro = True
            self.pikapro_version = str(getattr(self._pk, "__version__", "0.3.0"))
        except Exception:
            self.pikapro_version = "python-fallback"

        if self._use_native_pikapro:
            from pikapro.rl import VecEnv, action_table

            # Use exact pikapro 0.3.0 columns & action table
            self.layout = SlotObservation.from_columns(champions_vgc_columns())
            at = action_table(FORMAT)
            slot_size = self._pk.ActionSpace(FORMAT).slot_size
        else:
            self.layout = SlotObservation.from_columns(champions_vgc_columns())
            at = champions_vgc_action_table()
            slot_size = ChampionsActionSpace().slot_size

        raw = torch.load(self.checkpoint_path, weights_only=True, map_location="cpu")
        mcfg = raw.get("config", {})
        self.layout = self.layout.configured(mcfg)
        self.model = NativeSlotPolicyV2(
            self.layout,
            at,
            slot_size,
            width=int(mcfg.get("width", 256)),
            cond_dim=int(mcfg.get("cond_dim", 64)),
        ).to(self.device).eval()
        self.model.load_state_dict(raw["model"], strict=True)
        self.checkpoint_file_sha256 = self.ckpt_sha256
        self.model_param_sha256 = parameter_hash(self.model)
        self.model_sha256 = str(raw.get("model_sha256") or self.ckpt_sha256)
        self._action_space = ChampionsActionSpace()
        # Temporary hand-coded mask: Aurora Veil disabled without Snow or while already up.
        # Evidence for keeping/dropping it: docs/evidence/switch-aurora-veil-guard-counterfactual-v1.json.
        self.aurora_veil_guard = True

    def _open_session(self, packed_team: str):
        if self._use_native_pikapro:
            from pikapro.rl import ChannelSession

            return ChannelSession(FORMAT, masks="joint", username="CalmMindVGC", team=packed_team)
        return ShowdownChannelSession(REGULATION.doubles_format, masks="joint", username="CalmMindVGC", team=packed_team)

    def _shadow_tag_slots(self, mem, own, foes):
        """Only a revealed ability or an observed Mega form can establish Shadow Tag."""
        def abilities_of(form):
            abilities = self.dex["species"].get(form, {}).get("abilities", [])
            return {to_id(a) for a in (abilities.values() if isinstance(abilities, dict) else abilities)}

        mega = mem.opp_mega_species
        for sp in foes:
            if not sp or sp in mem.opp_fainted or mem.opp_hp.get(sp, 100) <= 0:
                continue
            if is_mega_form_of(mega, sp, self.dex):
                if abilities_of(mega) == {"shadowtag"}:
                    break
            elif to_id(mem.opp_revealed_ability.get(sp, "")) == "shadowtag":
                break
        else:
            return []
        blocked = []
        for i, spec in enumerate(own):
            if spec is None or spec.species_id in mem.own_fainted:
                continue
            if mem._own_is_ghost(spec.species_id) or own_request_item(mem, spec) == "shedshell":
                continue
            abilities = {spec.ability_id}
            if is_mega_form_of(mem.own_mega_species, spec.species_id, self.dex):
                abilities = abilities_of(mem.own_mega_species)
            if "shadowtag" not in abilities:
                blocked.append(i)
        return blocked

    def _own_move_lock_lines(self, mem: Any, spec: OwnMonSpec, slot_lbl: str) -> list[str]:
        """Protocol lines for Encore / Taunt / Disable on our active (pikapro tracks them as volatiles)."""
        sp = spec.species_id
        out: list[str] = []
        if sp in getattr(mem, "own_encore", {}):
            out.append(f"|-start|{slot_lbl}: {spec.species}|Encore")
        if sp in getattr(mem, "own_taunt", {}):
            out.append(f"|-start|{slot_lbl}: {spec.species}|move: Taunt")
        dis = getattr(mem, "own_disable", {}).get(sp)
        if dis and dis.get("move"):
            mv_name = str((self.dex["moves"].get(dis["move"]) or {}).get("name") or dis["move"])
            out.append(f"|-start|{slot_lbl}: {spec.species}|Disable|{mv_name}")
        perish = mem.perish_count(sp, is_opp=False) if hasattr(mem, "perish_count") else None
        if perish is not None:
            out.append(f"|-start|{slot_lbl}: {spec.species}|perish{perish}")
        return out

    def _format_human_command(
        self,
        cmd: str,
        phase: str,
        own_specs: list[OwnMonSpec],
        brought_specs: list[OwnMonSpec],
        own_actives: list[OwnMonSpec | None],
        opp_actives: list[str | None],
        struggle_slots: tuple[int, ...] = (),
    ) -> str:
        if cmd.startswith("team "):
            digits = [int(ch) - 1 for ch in cmd[5:].strip() if ch.isdigit()]
            names = [own_specs[i].species for i in digits if 0 <= i < len(own_specs)]
            if len(names) >= 4:
                return f"Leads: {names[0]} + {names[1]}  |  Back: {names[2]}, {names[3]}"
            return "Bring: " + ", ".join(names)

        opp_names = [
            (self.dex["species"].get(sp, {}).get("name", sp.title()) if sp else None)
            for sp in opp_actives
        ]
        parts = [p.strip() for p in cmd.split(",")]
        rendered = []
        for idx, part in enumerate(parts):
            actor = own_actives[idx] if idx < len(own_actives) else None
            actor_name = actor.species if actor else f"Slot {idx + 1}"
            toks = part.split()
            if not toks or toks[0] == "pass":
                if phase == "FORCE_SWITCH":
                    continue
                rendered.append(f"{actor_name}: Pass")
            elif toks[0] == "switch":
                sw_idx = int(toks[1]) - 1
                # pikapro ChannelSession switch indices 1..6 address the 6-mon side.pokemon roster order!
                target = own_specs[sw_idx].species if 0 <= sw_idx < len(own_specs) else f"Slot {toks[1]}"
                if phase == "FORCE_SWITCH":
                    rendered.append(f"Switch in: {target}")
                else:
                    rendered.append(f"{actor_name}: Switch → {target}")
            elif toks[0] == "move":
                if idx in struggle_slots:
                    rendered.append(f"{actor_name}: Struggle")
                    continue
                mv_idx = int(toks[1]) - 1
                mv_name = actor.moves[mv_idx] if (actor and 0 <= mv_idx < len(actor.moves)) else f"Move {toks[1]}"
                mega_tag = "[MEGA] " if "mega" in toks[2:] else ""
                tgt_str = ""
                for tok in toks[2:]:
                    if tok in ("+1", "1"):
                        tgt_str = f" → {opp_names[0]}" if (len(opp_names) >= 1 and opp_names[0]) else " → Opp L"
                    elif tok in ("+2", "2"):
                        tgt_str = f" → {opp_names[1]}" if (len(opp_names) >= 2 and opp_names[1]) else " → Opp R"
                    elif tok == "-1":
                        tgt_str = f" → {own_actives[0].species}" if (len(own_actives) >= 1 and own_actives[0]) else " → Ally L"
                    elif tok == "-2":
                        tgt_str = f" → {own_actives[1].species}" if (len(own_actives) >= 2 and own_actives[1]) else " → Ally R"
                rendered.append(f"{actor_name}: {mega_tag}{mv_name}{tgt_str}")
            else:
                rendered.append(f"{actor_name}: {part}")
        return "  |  ".join(rendered) if rendered else cmd

    def recommend(
        self,
        mem: SwitchBattleMemory,
        packed_team: str,
        phase: str,
        *,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Compute Top-K recommendations from current persistent battle memory."""
        t0 = time.perf_counter()
        own_specs = mem.own_specs
        enemy_valid = [sp for sp in mem.enemy_team if sp != "unknown"]
        if len(enemy_valid) < 2:
            return {"ok": False, "reason": "waiting_for_opponent_roster", "phase": phase}

        lines = [
            "|player|p1|CalmMindVGC||",
            "|player|p2|Opponent||",
            "|gametype|doubles",
            "|gen|9",
            "|tier|[Gen 9] Champions VGC 2026 Reg M-D",
            "|teamsize|p1|6",
            f"|teamsize|p2|{min(6, max(4, len(enemy_valid)))}",
            "|clearpoke",
        ]
        for m in own_specs:
            lines.append(f"|poke|p1|{m.details}|")
        for sp in enemy_valid[:6]:
            sp_name = self.dex["species"].get(sp, {}).get("name", sp.title())
            lines.append(f"|poke|p2|{sp_name}, L50|")
        lines.append("|teampreview|4")

        brought_specs: list[OwnMonSpec] = []
        own_act_specs: list[OwnMonSpec | None] = []
        opp_slot_names_for_fmt: list[str | None] = []
        pp_provenance_summary = "default"
        has_fixed_slots = hasattr(mem, "own_slots") and hasattr(mem, "opp_slots")

        if phase == "TEAM_PREVIEW":
            req: dict[str, Any] = {
                "teamPreview": True,
                "maxChosenTeamSize": 4,
                "side": {
                    "name": "CalmMindVGC",
                    "id": "p1",
                    "pokemon": [
                        {
                            "ident": f"p1: {m.species}",
                            "details": m.details,
                            "condition": f"{m.max_hp}/{m.max_hp}",
                            "active": False,
                            "stats": m.stats,
                            "moves": m.move_ids,
                            "baseAbility": m.ability_id,
                            "item": m.item_id,
                            "ability": m.ability_id,
                        }
                        for m in own_specs
                    ],
                },
                "rqid": 1,
            }
        elif has_fixed_slots:
            # Fixed 4-physical-slot protocol builder (SwitchBattleStateMachine):
            # preserves exact p1a/p1b and p2a/p2b indices including confirmed left/right vacancies!
            own_slot_ids: list[str | None] = [
                (s.species_id if (s.species_id in mem.own_by_id and (s.has_occupant or phase == "FORCE_SWITCH")) else None)
                for s in mem.own_slots[:2]
            ]
            # Belt-and-suspenders guard for pivot FORCE_SWITCH (Parting Shot / U-turn / Volt Switch / Flip Turn):
            # ensure any pending pivoting species occupies an open slot so fsw=[..., True] is never downgraded.
            if phase == "FORCE_SWITCH":
                pivots_guard = getattr(mem, "_pending_pivot_species", set())
                for sp_piv in pivots_guard:
                    if sp_piv in mem.own_by_id and sp_piv not in own_slot_ids:
                        for s_i in (0, 1):
                            if own_slot_ids[s_i] is None:
                                own_slot_ids[s_i] = sp_piv
                                break
            opp_slot_ids: list[str | None] = [
                (s.species_id if (s.has_occupant and s.species_id in enemy_valid[:6]) else None)
                for s in mem.opp_slots[:2]
            ]
            if not any(own_slot_ids) or not any(opp_slot_ids):
                return {"ok": False, "reason": "waiting_for_active_slots", "phase": phase}

            lines.append("|teamsize|p1|4")
            lines.append("|teamsize|p2|4")
            lines.append("|start")

            # Build 4 brought own mons; if one physical slot is CONFIRMED_VACANT, place a fainted
            # brought mon in that physical active slot so p1a/p1b stay aligned!
            non_null_own = [sp for sp in own_slot_ids if sp is not None]
            brought_ids: list[str] = list(non_null_own)
            for sp in mem.own_brought:
                if len(brought_ids) >= 4:
                    break
                if sp not in brought_ids and sp in mem.own_by_id:
                    brought_ids.append(sp)
            for m in own_specs:
                if len(brought_ids) >= 4:
                    break
                if m.species_id not in brought_ids:
                    brought_ids.append(m.species_id)

            fainted_pool = [
                sp for sp in brought_ids
                if sp not in non_null_own and (sp in mem.own_fainted or mem.own_hp.get(sp, (1, 1))[0] <= 0)
            ]
            slot_specs_2: list[OwnMonSpec | None] = [None, None]
            slot_is_vacant = [False, False]
            used_as_active: set[str] = set(non_null_own)
            for idx in (0, 1):
                if own_slot_ids[idx] is not None:
                    slot_specs_2[idx] = mem.own_by_id[own_slot_ids[idx]]
                else:
                    slot_is_vacant[idx] = True
                    placeholder = next((sp for sp in fainted_pool if sp not in used_as_active), None)
                    if placeholder is not None:
                        used_as_active.add(placeholder)
                        slot_specs_2[idx] = mem.own_by_id[placeholder]

            # Bench mons after the 2 physical active slots
            bench_ids = [sp for sp in brought_ids if sp not in used_as_active]
            ordered_brought_specs = [m for m in slot_specs_2 if m is not None] + [mem.own_by_id[sp] for sp in bench_ids]
            brought_specs = ordered_brought_specs[:4]
            own_act_specs = [None if slot_is_vacant[i] else slot_specs_2[i] for i in (0, 1)]

            # Feed fainted own bench mons before active switches
            for m in brought_specs:
                if m.species_id in used_as_active:
                    continue
                cur, mx = mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))
                if cur <= 0 or m.species_id in mem.own_fainted:
                    lines.append(f"|switch|p1a: {m.species}|{m.details}|{m.max_hp}/{m.max_hp}")
                    lines.append(f"|faint|p1a: {m.species}")

            for idx in (0, 1):
                slot_lbl = "p1a" if idx == 0 else "p1b"
                m = slot_specs_2[idx]
                if m is None:
                    continue
                cur, mx = mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))
                is_fnt = slot_is_vacant[idx] or cur <= 0 or m.species_id in mem.own_fainted
                if is_fnt:
                    lines.append(f"|switch|{slot_lbl}: {m.species}|{m.details}|1/{mx}")
                    lines.append(f"|faint|{slot_lbl}: {m.species}")
                else:
                    lines.append(f"|switch|{slot_lbl}: {m.species}|{m.details}|{cur}/{mx}")
                    if m.species_id in getattr(mem, "own_status", {}):
                        lines.append(f"|-status|{slot_lbl}: {m.species}|{mem.own_status[m.species_id]}")
                    end_line = own_enditem_line(mem, slot_lbl, m)
                    if end_line:
                        lines.append(end_line)
                    if is_mega_form_of(mem.own_mega_species, m.species_id, self.dex):
                        mega_name = self.dex["species"].get(mem.own_mega_species, {}).get("name", f"{m.species}-Mega")
                        lines.append(f"|detailschange|{slot_lbl}: {m.species}|{mega_name}, L50|")
                        lines.append(f"|-mega|{slot_lbl}: {m.species}|{m.species}|{m.item}")
                    if changed := mem.own_type_changes.get(m.species_id):
                        lines.append(f"|-start|{slot_lbl}: {m.species}|typechange|{changed.title()}")
                    for st_k, st_v in sorted(mem.own_boosts.get(m.species_id, {}).items()):
                        if st_v > 0:
                            lines.append(f"|-boost|{slot_lbl}: {m.species}|{st_k}|{st_v}")
                        elif st_v < 0:
                            lines.append(f"|-unboost|{slot_lbl}: {m.species}|{st_k}|{-st_v}")

            # Fixed physical opponent slots [p2a, p2b]
            declared_opp = enemy_valid[:6]
            opp_act_set = {sp for sp in opp_slot_ids if sp is not None}
            opp_fainted_all = [sp for sp in declared_opp if sp in mem.opp_fainted and sp not in opp_act_set]
            # Reserve a fainted opponent for any confirmed-vacant physical slot so p2a/p2b stay exact!
            opp_slot_faint_placeholder: list[str | None] = [None, None]
            used_fnt_opp: set[str] = set()
            for idx in (0, 1):
                if opp_slot_ids[idx] is None:
                    cand_fnt = next((sp for sp in opp_fainted_all if sp not in used_fnt_opp), None)
                    if cand_fnt is None:
                        cand_fnt = next((sp for sp in declared_opp if sp not in opp_act_set and sp not in used_fnt_opp), None)
                    if cand_fnt is not None:
                        used_fnt_opp.add(cand_fnt)
                        opp_slot_faint_placeholder[idx] = cand_fnt

            max_extra_opp = max(0, 4 - len(opp_act_set) - len(used_fnt_opp))
            extra_fnt_opp = [sp for sp in opp_fainted_all if sp not in used_fnt_opp][:max_extra_opp]
            for f_idx, sp in enumerate(extra_fnt_opp):
                slot_lbl = "p2a" if (f_idx % 2 == 0) else "p2b"
                sp_name = self.dex["species"].get(sp, {}).get("name", sp.title())
                lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|100/100")
                lines.append(f"|faint|{slot_lbl}: {sp_name}")

            rem_opp_slots = max(0, max_extra_opp - len(extra_fnt_opp))
            opp_alive_bench = [
                sp for sp in mem.opp_seen_in_battle
                if sp in declared_opp and sp not in opp_act_set and sp not in mem.opp_fainted and sp not in used_fnt_opp
            ][:rem_opp_slots]
            for b_idx, sp in enumerate(opp_alive_bench):
                slot_lbl = "p2a" if (b_idx % 2 == 0) else "p2b"
                sp_name = self.dex["species"].get(sp, {}).get("name", sp.title())
                pct = max(1, min(100, int(mem.opp_hp.get(sp, 100))))
                lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|{pct}/100")

            first_own_name = next((m.species for m in slot_specs_2 if m is not None), own_specs[0].species)
            for idx in (0, 1):
                slot_lbl = "p2a" if idx == 0 else "p2b"
                sp = opp_slot_ids[idx]
                if sp is None:
                    ph_sp = opp_slot_faint_placeholder[idx]
                    if ph_sp is not None:
                        ph_name = self.dex["species"].get(ph_sp, {}).get("name", ph_sp.title())
                        lines.append(f"|switch|{slot_lbl}: {ph_name}|{ph_name}, L50|1/100")
                        lines.append(f"|faint|{slot_lbl}: {ph_name}")
                    continue
                sp_name = self.dex["species"].get(sp, {}).get("name", sp.title())
                pct = mem.opp_hp.get(sp, 100)
                if pct <= 0 or sp in mem.opp_fainted:
                    lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|1/100")
                    lines.append(f"|faint|{slot_lbl}: {sp_name}")
                    continue
                lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|{pct}/100")
                if sp in getattr(mem, "opp_status", {}):
                    lines.append(f"|-status|{slot_lbl}: {sp_name}|{mem.opp_status[sp]}")
                if is_mega_form_of(mem.opp_mega_species, sp, self.dex):
                    mega_name = self.dex["species"].get(mem.opp_mega_species, {}).get("name", f"{sp_name}-Mega")
                    lines.append(f"|detailschange|{slot_lbl}: {sp_name}|{mega_name}, L50|")
                    lines.append(f"|-mega|{slot_lbl}: {sp_name}|{sp_name}|")
                if changed := mem.opp_type_changes.get(sp):
                    lines.append(f"|-start|{slot_lbl}: {sp_name}|typechange|{changed.title()}")
                if sp in mem.opp_revealed_ability:
                    lines.append(f"|-ability|{slot_lbl}: {sp_name}|{mem.opp_revealed_ability[sp]}")
                if sp in mem.opp_revealed_item:
                    lines.append(f"|-item|{slot_lbl}: {sp_name}|{mem.opp_revealed_item[sp]}")
                opp_perish = mem.perish_count(sp, is_opp=True) if hasattr(mem, "perish_count") else None
                if opp_perish is not None:
                    lines.append(f"|-start|{slot_lbl}: {sp_name}|perish{opp_perish}")
                for st_k, st_v in sorted(mem.opp_boosts.get(sp, {}).items()):
                    if st_v > 0:
                        lines.append(f"|-boost|{slot_lbl}: {sp_name}|{st_k}|{st_v}")
                    elif st_v < 0:
                        lines.append(f"|-unboost|{slot_lbl}: {sp_name}|{st_k}|{-st_v}")
                for mv in mem.opp_revealed_moves.get(sp, []):
                    lines.append(f"|move|{slot_lbl}: {sp_name}|{mv}|p1a: {first_own_name}")

            opp_slot_names_for_fmt = list(opp_slot_ids)

            if mem.weather:
                proto_w = "Snowscape" if mem.weather.lower() in ("snow", "hail", "snowscape") else mem.weather
                lines.append(f"|-weather|{proto_w}")
            if mem.terrain:
                lines.append(f"|-fieldstart|move: {mem.terrain}")
            if mem.trick_room:
                lines.append("|-fieldstart|move: Trick Room")
            lines.extend(side_condition_lines(mem))
            # Emit active partial-trapping volatile lines (e.g. Whirlpool / Fire Spin) before |turn|
            own_trapped_map = getattr(mem, "own_trapped", {})
            for idx in (0, 1):
                m_tr = own_act_specs[idx]
                if m_tr is None or m_tr.species_id not in own_trapped_map:
                    continue
                tinfo = own_trapped_map[m_tr.species_id]
                mv_disp = str(tinfo.get("move_name") or tinfo.get("move") or "Whirlpool")
                slot_lbl = "p1a" if idx == 0 else "p1b"
                src_sp = tinfo.get("source")
                of_part = ""
                if src_sp and src_sp in opp_slot_ids:
                    o_idx = opp_slot_ids.index(src_sp)
                    o_lbl = "p2a" if o_idx == 0 else "p2b"
                    o_name = self.dex["species"].get(src_sp, {}).get("name", src_sp.title())
                    of_part = f"|[of] {o_lbl}: {o_name}"
                lines.append(f"|-activate|{slot_lbl}: {m_tr.species}|move: {mv_disp}{of_part}")
            for idx in (0, 1):
                if own_act_specs[idx] is not None:
                    lines.extend(self._own_move_lock_lines(mem, own_act_specs[idx], "p1a" if idx == 0 else "p1b"))
            lines.append(f"|turn|{max(1, mem.turn)}")

            side_pokes = []
            n_active_pokes = sum(1 for m in slot_specs_2 if m is not None)
            for idx, m in enumerate(brought_specs):
                cur, mx = mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))
                is_fnt = (
                    (idx < 2 and slot_is_vacant[idx] and slot_specs_2[idx] is m)
                    or cur <= 0
                    or m.species_id in mem.own_fainted
                )
                side_pokes.append({
                    "ident": f"p1: {m.species}",
                    "details": m.details,
                    "condition": "0 fnt" if is_fnt else f"{cur}/{mx}",
                    "active": idx < n_active_pokes,
                    "stats": m.stats,
                    "moves": m.move_ids,
                    "baseAbility": m.ability_id,
                    "item": own_request_item(mem, m),
                    "ability": m.ability_id,
                })

            if phase == "FORCE_SWITCH":
                pivots = getattr(mem, "_pending_pivot_species", set())
                fsw = [
                    bool(
                        m is not None
                        and (
                            mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))[0] <= 0
                            or m.species_id in mem.own_fainted
                            or m.species_id in pivots
                        )
                    )
                    for m in slot_specs_2
                ]
                if not any(fsw):
                    phase = "TURN_DECISION"
                else:
                    req = {
                        "forceSwitch": fsw,
                        "side": {"name": "CalmMindVGC", "id": "p1", "pokemon": side_pokes},
                        "rqid": max(2, mem.turn + 1),
                    }

            if phase != "FORCE_SWITCH":
                active_req: list[dict[str, Any] | None] = []
                seen_prov: set[str] = set()
                pp_store = getattr(mem, "own_move_pp", {})
                prov_store = getattr(mem, "own_move_pp_provenance", {})
                dis_store = getattr(mem, "own_disabled_moves", {})
                lock_fn = getattr(mem, "own_move_locked_out", None)
                snow_active = str(mem.weather or "").lower() in ("snow", "hail", "snowscape")
                veil_already_up = "Aurora Veil" in mem.own_side_conditions
                ally_has_snow_move = any(
                    m2 is not None and any(mv2 in ("snowscape", "hail", "chillyreception") for mv2 in m2.move_ids)
                    for m2 in own_act_specs
                )
                dex_species = self.dex.get("species", {})
                for idx in (0, 1):
                    m = own_act_specs[idx]
                    if m is None:
                        active_req.append(None)
                        continue
                    stayed_on_field = mem.own_turns_on_field.get(m.species_id, 0) >= 1
                    locked_mv = mem.own_choice_locked_move.get(m.species_id)
                    if locked_mv not in m.move_ids:
                        locked_mv = None
                    mon_pp = pp_store.get(m.species_id, {})
                    mon_prov = prov_store.get(m.species_id, {})
                    mon_dis = dis_store.get(m.species_id, set())
                    self_can_mega_snow = False
                    if m.can_mega and not mem.own_mega_used:
                        mega_entry = dex_species.get(f"{m.species_id}mega") or {}
                        raw_abs = mega_entry.get("abilities") or []
                        abs_iter = raw_abs.values() if isinstance(raw_abs, dict) else raw_abs
                        # The dex lists abilities as ids ("snowwarning"); comparing names never matched,
                        # which masked turn-1 Mega Froslass + Aurora Veil (Dec 7 counterfactual).
                        mega_abs = [to_id(str(v)) for v in abs_iter]
                        self_can_mega_snow = "snowwarning" in mega_abs
                    aurora_veil_blocked = self.aurora_veil_guard and (
                        veil_already_up or (not snow_active and not self_can_mega_snow and not ally_has_snow_move)
                    )
                    moves_payload = []
                    for mv in m.moves:
                        mid = to_id(mv)
                        cur_pp, max_pp = mon_pp.get(mid, (8, 8))
                        seen_prov.add(mon_prov.get(mid, "default"))
                        is_dis = bool(
                            cur_pp <= 0
                            or mid in mon_dis
                            or (stayed_on_field and mid in ("fakeout", "firstimpression"))
                            or (locked_mv is not None and mid != locked_mv)
                            or (mid == "auroraveil" and aurora_veil_blocked)
                            or (lock_fn is not None and lock_fn(m.species_id, mid))
                        )
                        moves_payload.append({
                            "move": mv,
                            "id": mid,
                            "pp": cur_pp,
                            "maxpp": max_pp,
                            "target": str(self.dex["moves"].get(mid, {}).get("target") or "normal"),
                            "disabled": is_dis,
                        })
                    # Undo a soft Veil guard only when no actual move restriction blocks it.
                    if moves_payload and all(mp["disabled"] for mp in moves_payload):
                        for mp in moves_payload:
                            if (mp["id"] == "auroraveil" and mp["pp"] > 0 and mp["id"] not in mon_dis
                                    and locked_mv in (None, mp["id"])
                                    and not (lock_fn and lock_fn(m.species_id, mp["id"]))):
                                mp["disabled"] = False
                    entry: dict[str, Any] = {"moves": moves_payload}
                    if m.can_mega and not mem.own_mega_used:
                        entry["canMegaEvo"] = True
                    if m.species_id in getattr(mem, "own_trapped", {}):
                        entry["trapped"] = True
                    active_req.append(entry)
                if "menu_verified" in seen_prov:
                    pp_provenance_summary = "menu_verified"
                elif "dex_tracked" in seen_prov:
                    pp_provenance_summary = "dex_tracked"
                req = {
                    "active": active_req,
                    "side": {"name": "CalmMindVGC", "id": "p1", "pokemon": side_pokes},
                    "rqid": max(2, mem.turn + 1),
                }
        else:
            # Legacy SwitchBattleMemory path (kept intact for side-by-side replay comparison!)
            opp_slot_names_for_fmt = list(mem.opp_actives)
            own_act_ids = [sp for sp in mem.own_actives if sp in mem.own_by_id]
            opp_act_ids = [sp for sp in mem.opp_actives if sp != "unknown"]
            if not own_act_ids or not opp_act_ids:
                return {"ok": False, "reason": "waiting_for_active_slots", "phase": phase}

            lines.append("|teamsize|p1|4")
            lines.append("|teamsize|p2|4")
            lines.append("|start")
            # Build brought 4 ordering: actives first, then known brought bench, then remaining alive
            brought_ids = list(own_act_ids)
            for sp in mem.own_brought:
                if len(brought_ids) >= 4:
                    break
                if sp not in brought_ids and sp in mem.own_by_id:
                    brought_ids.append(sp)
            for m in own_specs:
                if len(brought_ids) >= 4:
                    break
                if m.species_id not in brought_ids:
                    brought_ids.append(m.species_id)

            brought_specs = [mem.own_by_id[sp] for sp in brought_ids]
            own_act_specs = [mem.own_by_id[sp] for sp in own_act_ids[:2]]

            # Feed fainted own bench mons before active switches so own_side.fainted matches VecEnv
            own_act_set = {m.species_id for m in own_act_specs}
            for m in brought_specs:
                if m.species_id in own_act_set:
                    continue
                cur, mx = mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))
                if cur <= 0 or m.species_id in mem.own_fainted:
                    lines.append(f"|switch|p1a: {m.species}|{m.details}|{m.max_hp}/{m.max_hp}")
                    lines.append(f"|faint|p1a: {m.species}")

            for idx, m in enumerate(own_act_specs):
                slot_lbl = "p1a" if idx == 0 else "p1b"
                cur, mx = mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))
                is_fnt = cur <= 0 or m.species_id in mem.own_fainted
                if is_fnt:
                    lines.append(f"|switch|{slot_lbl}: {m.species}|{m.details}|1/{mx}")
                    lines.append(f"|faint|{slot_lbl}: {m.species}")
                else:
                    lines.append(f"|switch|{slot_lbl}: {m.species}|{m.details}|{cur}/{mx}")
                    if m.species_id in getattr(mem, "own_status", {}):
                        lines.append(f"|-status|{slot_lbl}: {m.species}|{mem.own_status[m.species_id]}")
                    end_line = own_enditem_line(mem, slot_lbl, m)
                    if end_line:
                        lines.append(end_line)
                    if is_mega_form_of(mem.own_mega_species, m.species_id, self.dex):
                        mega_name = self.dex["species"].get(mem.own_mega_species, {}).get("name", f"{m.species}-Mega")
                        lines.append(f"|detailschange|{slot_lbl}: {m.species}|{mega_name}, L50|")
                        lines.append(f"|-mega|{slot_lbl}: {m.species}|{m.species}|{m.item}")
                    if changed := mem.own_type_changes.get(m.species_id):
                        lines.append(f"|-start|{slot_lbl}: {m.species}|typechange|{changed.title()}")
                    for st_k, st_v in sorted(mem.own_boosts.get(m.species_id, {}).items()):
                        if st_v > 0:
                            lines.append(f"|-boost|{slot_lbl}: {m.species}|{st_k}|{st_v}")
                        elif st_v < 0:
                            lines.append(f"|-unboost|{slot_lbl}: {m.species}|{st_k}|{-st_v}")

            # Feed fainted opponents (and revealed switched-out bench opponents) BEFORE active
            # switches so pikapro tracks exact foe_side.fainted (fainted/4) and foeN.fainted=1.0!
            declared_opp = enemy_valid[:6]
            opp_act_capped = [sp for sp in opp_act_ids[:2] if sp in declared_opp]
            opp_act_set = set(opp_act_capped)
            max_extra_opp = max(0, 4 - len(opp_act_capped))
            opp_fainted_bench = [
                sp for sp in declared_opp if sp in mem.opp_fainted and sp not in opp_act_set
            ][:max_extra_opp]
            for f_idx, sp in enumerate(opp_fainted_bench):
                slot_lbl = "p2a" if (f_idx % 2 == 0) else "p2b"
                sp_name = self.dex["species"].get(sp, {}).get("name", sp.title())
                lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|100/100")
                lines.append(f"|faint|{slot_lbl}: {sp_name}")

            rem_opp_slots = max(0, max_extra_opp - len(opp_fainted_bench))
            opp_alive_bench = [
                sp for sp in mem.opp_seen_in_battle
                if sp in declared_opp and sp not in opp_act_set and sp not in mem.opp_fainted
            ][:rem_opp_slots]
            for b_idx, sp in enumerate(opp_alive_bench):
                slot_lbl = "p2a" if (b_idx % 2 == 0) else "p2b"
                sp_name = self.dex["species"].get(sp, {}).get("name", sp.title())
                pct = max(1, min(100, int(mem.opp_hp.get(sp, 100))))
                lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|{pct}/100")

            for idx, sp in enumerate(opp_act_capped):
                slot_lbl = "p2a" if idx == 0 else "p2b"
                sp_name = self.dex["species"].get(sp, {}).get("name", sp.title())
                pct = mem.opp_hp.get(sp, 100)
                is_fnt = pct <= 0 or sp in mem.opp_fainted
                if is_fnt:
                    lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|1/100")
                    lines.append(f"|faint|{slot_lbl}: {sp_name}")
                    continue
                lines.append(f"|switch|{slot_lbl}: {sp_name}|{sp_name}, L50|{pct}/100")
                if sp in getattr(mem, "opp_status", {}):
                    lines.append(f"|-status|{slot_lbl}: {sp_name}|{mem.opp_status[sp]}")
                if is_mega_form_of(mem.opp_mega_species, sp, self.dex):
                    mega_name = self.dex["species"].get(mem.opp_mega_species, {}).get("name", f"{sp_name}-Mega")
                    lines.append(f"|detailschange|{slot_lbl}: {sp_name}|{mega_name}, L50|")
                    lines.append(f"|-mega|{slot_lbl}: {sp_name}|{sp_name}|")
                if changed := mem.opp_type_changes.get(sp):
                    lines.append(f"|-start|{slot_lbl}: {sp_name}|typechange|{changed.title()}")
                if sp in mem.opp_revealed_ability:
                    lines.append(f"|-ability|{slot_lbl}: {sp_name}|{mem.opp_revealed_ability[sp]}")
                if sp in mem.opp_revealed_item:
                    lines.append(f"|-item|{slot_lbl}: {sp_name}|{mem.opp_revealed_item[sp]}")
                opp_perish = mem.perish_count(sp, is_opp=True) if hasattr(mem, "perish_count") else None
                if opp_perish is not None:
                    lines.append(f"|-start|{slot_lbl}: {sp_name}|perish{opp_perish}")
                for st_k, st_v in sorted(mem.opp_boosts.get(sp, {}).items()):
                    if st_v > 0:
                        lines.append(f"|-boost|{slot_lbl}: {sp_name}|{st_k}|{st_v}")
                    elif st_v < 0:
                        lines.append(f"|-unboost|{slot_lbl}: {sp_name}|{st_k}|{-st_v}")
                for mv in mem.opp_revealed_moves.get(sp, []):
                    lines.append(f"|move|{slot_lbl}: {sp_name}|{mv}|p1a: {own_act_specs[0].species}")

            # Feed active field state (weather, terrain, screens, Tailwind, Trick Room)
            if mem.weather:
                proto_w = "Snowscape" if mem.weather.lower() in ("snow", "hail", "snowscape") else mem.weather
                lines.append(f"|-weather|{proto_w}")
            if mem.terrain:
                lines.append(f"|-fieldstart|move: {mem.terrain}")
            if mem.trick_room:
                lines.append("|-fieldstart|move: Trick Room")
            lines.extend(side_condition_lines(mem))
            for idx, m_lk in enumerate(own_act_specs[:2]):
                if m_lk is not None:
                    lines.extend(self._own_move_lock_lines(mem, m_lk, "p1a" if idx == 0 else "p1b"))

            lines.append(f"|turn|{max(1, mem.turn)}")

            # Showdown protocol requires side.pokemon to list active slots first (indices 0, 1),
            # followed by the brought bench mons (indices 2, 3). pikapro's action indices
            # (40 + k, k=0..5) always index canonical packed_team / own_specs[k]!
            side_pokes = []
            for idx, m in enumerate(brought_specs):
                cur, mx = mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))
                is_fnt = cur <= 0 or m.species_id in mem.own_fainted
                side_pokes.append({
                    "ident": f"p1: {m.species}",
                    "details": m.details,
                    "condition": "0 fnt" if is_fnt else f"{cur}/{mx}",
                    "active": idx < len(own_act_specs),
                    "stats": m.stats,
                    "moves": m.move_ids,
                    "baseAbility": m.ability_id,
                    "item": own_request_item(mem, m),
                    "ability": m.ability_id,
                })

            if phase == "FORCE_SWITCH":
                fsw = [
                    (mem.own_hp.get(m.species_id, (m.max_hp, m.max_hp))[0] <= 0 or m.species_id in mem.own_fainted)
                    for m in own_act_specs
                ]
                if not any(fsw):
                    # Voluntary switch preview: treat as normal TURN_DECISION so user sees best move OR switch
                    phase = "TURN_DECISION"
                else:
                    req = {
                        "forceSwitch": fsw,
                        "side": {"name": "CalmMindVGC", "id": "p1", "pokemon": side_pokes},
                        "rqid": max(2, mem.turn + 1),
                    }

            if phase != "FORCE_SWITCH":
                active_req = []
                for m in own_act_specs:
                    stayed_on_field = mem.own_turns_on_field.get(m.species_id, 0) >= 1
                    locked_mv = mem.own_choice_locked_move.get(m.species_id)
                    if locked_mv not in m.move_ids:
                        locked_mv = None
                    entry: dict[str, Any] = {
                        "moves": [
                            {
                                "move": mv,
                                "id": to_id(mv),
                                "pp": 8,
                                "maxpp": 8,
                                "target": str(self.dex["moves"].get(to_id(mv), {}).get("target") or "normal"),
                                "disabled": bool(
                                    (stayed_on_field and to_id(mv) in ("fakeout", "firstimpression"))
                                    or (locked_mv is not None and to_id(mv) != locked_mv)
                                    or (
                                        hasattr(mem, "own_move_locked_out")
                                        and mem.own_move_locked_out(m.species_id, to_id(mv))
                                    )
                                ),
                            }
                            for mv in m.moves
                        ]
                    }
                    if m.can_mega and not mem.own_mega_used:
                        entry["canMegaEvo"] = True
                    if m.species_id in getattr(mem, "own_trapped", {}):
                        entry["trapped"] = True
                    active_req.append(entry)
                req = {
                    "active": active_req,
                    "side": {"name": "CalmMindVGC", "id": "p1", "pokemon": side_pokes},
                    "rqid": max(2, mem.turn + 1),
                }

        shadow_tag = []
        if req.get("active") and any(not p["active"] and "fnt" not in p["condition"] for p in req["side"]["pokemon"]):
            shadow_tag = self._shadow_tag_slots(mem, own_act_specs, opp_slot_names_for_fmt)
            # Showdown withholds hidden trapping on the last active until a switch is tried.
            last = max((i for i, spec in enumerate(own_act_specs) if spec is not None), default=-1)
            for index in shadow_tag:
                slot = req["active"][index]
                if not slot.get("trapped"):
                    slot["maybeTrapped" if index == last else "trapped"] = True
        forced = []
        for index, slot in enumerate(req.get("active") or []):
            moves = (slot or {}).get("moves", [])
            if moves and all(move.get("disabled") for move in moves):
                slot["moves"] = [{"move": "Struggle", "id": "struggle", "target": "randomNormal", "disabled": False}]
                slot.pop("canMegaEvo", None)
                forced.append(index)
        struggle_slots = tuple(forced)
        sess = self._open_session(packed_team)
        sess.feed_many(lines)
        sess.feed("|request|" + json.dumps(req, separators=(",", ":")))
        if not sess.needs_action or sess.error:
            return {
                "ok": False,
                "reason": f"channel_error:{sess.error or 'no_action'}",
                "phase": phase,
                "latency_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            }

        status = None
        if self.layout.status_version:
            history = mem.public_status(own_act_specs, opp_slot_names_for_fmt)
            status = history.encode(sess.view, "p1", req.get("active", []), sess.mask)
        obs = self.layout.encode(sess.obs, sess.view, status)
        mask = sess.mask.copy()
        if shadow_tag:
            # Keep the public observation aligned with the simulator, then avoid a failed switch on hardware.
            space = sess.view.space
            pairs = mask[:space.slot_size ** 2].reshape(space.slot_size, space.slot_size)
            for index in shadow_tag:
                (pairs if index == 0 else pairs.T)[space.switch_base:space.pass_index] = False
        if req.get("forceSwitch"):
            space = sess.view.space
            double_pass = space.joint_index([space.pass_index, space.pass_index])
            if mask[double_pass] and int(mask.sum()) > 1:
                mask[double_pass] = False
        if not mask.any():
            return {"ok": False, "reason": "empty_legal_mask", "phase": phase}

        with torch.inference_mode():
            logits, value = self.model(
                torch.as_tensor(obs, device=self.device).unsqueeze(0),
                torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0),
            )
            logits_np = logits.squeeze(0).cpu().numpy()
            val = float(value.item())

        masked = np.where(mask, logits_np, -1e9)
        probs = np.exp(masked - masked.max())
        probs = probs / max(float(probs.sum()), 1e-12)
        legal_indices = np.flatnonzero(mask)
        ranked_all = legal_indices[np.argsort(-probs[legal_indices])]
        ranked_legal = ranked_all[:top_k]

        def _protect_warnings_for_cmd(raw_cmd: str) -> list[dict[str, Any]]:
            if phase != "TURN_DECISION":
                return []
            streaks = getattr(mem, "own_protect_streak", {}) or {}
            if not streaks:
                return []
            warns: list[dict[str, Any]] = []
            for s_i, part in enumerate(raw_cmd.split(",")):
                if s_i in struggle_slots:
                    continue
                if s_i >= len(own_act_specs):
                    break
                m_spec = own_act_specs[s_i]
                if m_spec is None:
                    continue
                streak = int(streaks.get(m_spec.species_id, 0))
                if streak < 1:
                    continue
                toks = part.strip().split()
                if len(toks) >= 2 and toks[0] == "move" and toks[1].isdigit():
                    mv_idx = int(toks[1]) - 1
                    if 0 <= mv_idx < len(m_spec.move_ids) and m_spec.move_ids[mv_idx] in PROTECT_STALL_MOVES:
                        mv_disp = m_spec.moves[mv_idx] if mv_idx < len(m_spec.moves) else m_spec.move_ids[mv_idx].title()
                        attempt = streak + 1
                        odds_pct = round(100.0 / (3 ** streak), 1)
                        warns.append({
                            "slot": s_i,
                            "species": m_spec.species,
                            "move": mv_disp,
                            "streak": streak,
                            "attempt": attempt,
                            "success_pct": odds_pct,
                            "text": f"Consecutive {mv_disp} (#{attempt}, ~{odds_pct:.0f}% odds)",
                        })
            return warns

        candidates = []
        fmt_opp = opp_slot_names_for_fmt if has_fixed_slots else list(mem.opp_actives)
        for idx in ranked_legal:
            act_idx = int(idx)
            raw_cmd = self._action_space.format_choice(act_idx)
            human = self._format_human_command(
                raw_cmd, phase, own_specs, brought_specs, own_act_specs, fmt_opp, struggle_slots
            )
            pwarns = _protect_warnings_for_cmd(raw_cmd)
            cand_obj: dict[str, Any] = {
                "command": raw_cmd,
                "human": human,
                "prob": round(float(probs[act_idx]), 4),
            }
            if pwarns:
                cand_obj["protect_warnings"] = pwarns
            candidates.append(cand_obj)

        non_protect_alt: dict[str, Any] | None = None
        if candidates and candidates[0].get("protect_warnings"):
            for idx in ranked_all:
                act_idx = int(idx)
                raw_cmd = self._action_space.format_choice(act_idx)
                if not _protect_warnings_for_cmd(raw_cmd):
                    non_protect_alt = {
                        "command": raw_cmd,
                        "human": self._format_human_command(
                            raw_cmd, phase, own_specs, brought_specs, own_act_specs, fmt_opp, struggle_slots
                        ),
                        "prob": round(float(probs[act_idx]), 4),
                    }
                    break

        return {
            "ok": True,
            "phase": phase,
            "turn": mem.turn,
            "battle_index": mem.battle_index,
            "decision_rev": getattr(mem, "decision_rev", 0),
            "choice_reason": getattr(mem, "choice_reason", phase),
            "pp_provenance": pp_provenance_summary,
            "checkpoint_file_sha256": self.checkpoint_file_sha256,
            "model_param_sha256": self.model_param_sha256,
            "value": round(val, 4),
            "win_prob_pct": round(50.0 * (val + 1.0), 1),
            "legal_actions": int(mask.sum()),
            "candidates": candidates,
            "non_protect_alternative": non_protect_alt,
            "top_command": candidates[0]["command"] if candidates else None,
            "top_human": candidates[0]["human"] if candidates else None,
            "latency_ms": round(1000.0 * (time.perf_counter() - t0), 2),
            "engine": f"pikapro-{self.pikapro_version}",
        }


class LatestFrameGrabber:
    """Background grabber for live DirectShow cameras so CV always sees the newest frame."""

    def __init__(self, source_index: int, source_name: str, *, width: int = 1920, height: int = 1080):
        self.source_index = source_index
        self.source_name = source_name
        self.width = width
        self.height = height
        self._cap = cv2.VideoCapture(source_index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera index {source_index} ({source_name!r})")
        if "obs" not in source_name.lower():
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, 60)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._frames_grabbed = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="switch-frame-grabber", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, fr = self._cap.read()
            if ok and fr is not None:
                if fr.shape[1] != self.width or fr.shape[0] != self.height:
                    fr = cv2.resize(fr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                with self._lock:
                    self._latest = fr
                    self._latest_ts = time.monotonic()
                    self._frames_grabbed += 1
            else:
                time.sleep(0.02)

    def read_latest(self) -> tuple[np.ndarray | None, float, int]:
        with self._lock:
            return (self._latest.copy() if self._latest is not None else None), self._latest_ts, self._frames_grabbed

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._cap.release()


class SwitchSessionLogger:
    """Async structured JSONL + keyframe logger aligned to OBS recording timestamps."""

    def __init__(self, log_dir: Path, meta: dict[str, Any]):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.kf_dir = self.log_dir / "keyframes"
        self.kf_dir.mkdir(exist_ok=True)
        (self.log_dir / "session_meta.json").write_text(
            json.dumps({"schema": "switch-live-shadow-v1", "no_input_shadow_only": True, **meta}, indent=2) + "\n",
            encoding="utf-8",
        )
        self._fh = (self.log_dir / "events.jsonl").open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._kf_q: queue.Queue[tuple[Path, np.ndarray]] = queue.Queue(maxsize=32)
        self._stop = threading.Event()
        self._writer = threading.Thread(target=self._kf_loop, name="switch-kf-writer", daemon=True)
        self._writer.start()

    def _kf_loop(self) -> None:
        while not self._stop.is_set() or not self._kf_q.empty():
            try:
                path, frame = self._kf_q.get(timeout=0.1)
            except queue.Empty:
                continue
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])

    def log_event(self, kind: str, elapsed_s: float, **fields: Any) -> None:
        row = {
            "utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(elapsed_s, 2),
            "kind": kind,
            **fields,
        }
        with self._lock:
            self._fh.write(json.dumps(row, default=str) + "\n")
            self._fh.flush()

    def save_keyframe(self, name: str, frame: np.ndarray) -> str | None:
        path = self.kf_dir / name
        try:
            self._kf_q.put_nowait((path, frame.copy()))
            return str(path.relative_to(self.log_dir))
        except queue.Full:
            return None

    def close(self) -> None:
        self._stop.set()
        self._writer.join(timeout=5.0)
        with self._lock:
            self._fh.close()
