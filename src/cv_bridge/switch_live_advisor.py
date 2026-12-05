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
import json
import math
import queue
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from config.regulation import REGULATION
from src.cv_bridge.perception import PerceptionModule
from src.doubles.selfplay.md_channel_session import (
    ChampionsActionSpace,
    ShowdownChannelSession,
    champions_vgc_action_table,
    champions_vgc_columns,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = ROOT / "cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt"
DEFAULT_TEAM_PATH = ROOT / "teams/reg_md_team.txt"
DEFAULT_DEX_PATH = ROOT / "data/reg_md/showdown_dex_fa76963.json"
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


def to_id(text: str | None) -> str:
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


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
        idata = items_dex.get(item_id)
        can_mega = isinstance(idata, dict) and bool(idata.get("megaStone") or idata.get("megaEvolves"))
        if not can_mega and item_id.endswith(("ite", "itex", "itey", "iteg", "itez")) and item_id not in ("eviolite", "floatstone"):
            if f"{sp_id}mega" in species_dex or f"{sp_id}megax" in species_dex or f"{sp_id}megay" in species_dex:
                can_mega = True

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
        ))

    packed = "]".join(m.packed() for m in specs)
    return specs, packed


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
) -> list[str] | None:
    """Read the user's 4 selected Pokémon (in 1-2-3-4 bring order) from Switch Team Preview.

    Returns a 4-element list of ``species_id`` ordered ``[lead_a, lead_b, back_1, back_2]``
    once all 4 cards show the bright white selection ribbon on the left edge, or ``None``
    while fewer than 4 Pokémon are selected.
    """
    if frame is None or frame.size == 0 or len(own_specs) < 4:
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

    if len(selected_rows) != 4:
        return None

    # Read 1..4 order digits inside the 4 bright ribbons when OCR is available
    row_to_order: dict[int, int] = {}
    used_orders: set[int] = set()
    if perc.ocr_enabled:
        for row_idx, crop in selected_rows:
            raw = perc._ocr_crop(crop) or ""
            m = re.search(r"[1-4]", raw)
            if m:
                digit = int(m.group(0))
                if digit not in used_orders:
                    row_to_order[row_idx] = digit
                    used_orders.add(digit)

    # If exactly 3 digits were read cleanly, deduce the 4th by elimination
    if len(row_to_order) == 3:
        missing_digit = next(iter({1, 2, 3, 4} - used_orders))
        for row_idx, _ in selected_rows:
            if row_idx not in row_to_order:
                row_to_order[row_idx] = missing_digit
                break

    if len(row_to_order) == 4:
        ordered_rows = [r for r, _ in sorted(row_to_order.items(), key=lambda kv: kv[1])]
    else:
        ordered_rows = [r for r, _ in selected_rows]

    return [own_specs[r].species_id for r in ordered_rows]


class SwitchBattleMemory:
    """Persistent match-scoped state accumulated from Switch 1.3.0 CV observations."""

    def __init__(self, own_specs: list[OwnMonSpec], dex: dict[str, Any]):
        self.own_specs = own_specs
        self.own_by_id = {m.species_id: m for m in own_specs}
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

    def reset_battle(self) -> None:
        self.battle_index += 1
        self.turn = 0
        self.in_battle = False
        self.battle_over = False
        self.prev_state = "UNKNOWN"
        self.tp_votes: list[list[str]] = []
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
        self._recent_boost_keys: deque[tuple[float, str]] = deque(maxlen=24)
        self._last_decision_t_s: float = -1e9
        self._last_active_turn_key: tuple[int, tuple[str, ...]] | None = None
        self.own_mega_used = False
        self.own_mega_species: str | None = None
        self.opp_mega_species: str | None = None
        self.weather: str | None = None
        self.terrain: str | None = None
        self.own_side_conditions: set[str] = set()
        self.trick_room = False
        self.opp_revealed_moves: dict[str, list[str]] = {}
        self.opp_revealed_ability: dict[str, str] = {}
        self.opp_revealed_item: dict[str, str] = {}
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
        """Record the user's 4 selected Pokémon from Switch Team Preview ribbons."""
        if not selected_ids or len(selected_ids) != 4:
            return False
        valid = [sp for sp in selected_ids if sp in self.own_by_id]
        if len(valid) != 4 or len(set(valid)) != 4:
            return False
        changed = valid != self.own_brought
        if changed:
            self.own_brought = list(valid)
            self._tp_own_brought_locked = True
            names = [self.own_by_id[sp].species for sp in valid]
            self._add_event(
                t_s,
                "brought",
                f"Selected 4: {names[0]} + {names[1]} | Back: {names[2]}, {names[3]}",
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
            voted.append(counts.most_common(1)[0][0] if counts else "unknown")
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
            if raw_sp.endswith(("mega", "megax", "megay")) and raw_sp.startswith(sp) and not self.own_mega_used:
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
            if raw_sp.endswith(("mega", "megax", "megay")) and raw_sp.startswith(sp):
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

    def _parse_stat_changes_from_log(self, t_s: float, log_text: str) -> None:
        low = log_text.lower()
        if "stat changes were eliminated" in low or "haze" in low and "eliminated" in low:
            self.own_boosts.clear()
            self.opp_boosts.clear()
            return
        # Determine direction & magnitude (tolerating trailing '!' -> 'l'/'1' EasyOCR noise)
        delta = 0
        if re.search(r"rose\s+drastically", low):
            delta = 3
        elif re.search(r"rose\s+sharply", low):
            delta = 2
        elif re.search(r"\brose\b|rosel\b|rose1\b", low):
            delta = 1
        elif re.search(r"fell\s+severely", low):
            delta = -3
        elif re.search(r"fell\s+harshly", low):
            delta = -2
        elif re.search(r"\bfell\b|felll\b|fell1\b", low):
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
                if self._species_in_text(sp, low):
                    targets.append(sp)
        else:
            for sp in self.own_actives:
                if self._species_in_text(sp, low):
                    targets.append(sp)
        for sp in targets:
            for st_key in stats:
                self._apply_boost(t_s, is_opp, sp, st_key, delta)

    def update_log_and_popups(self, t_s: float, log_text: str | None, popups: list[dict[str, Any]]) -> None:
        if log_text:
            norm_log = re.sub(r"[^a-z0-9 ]+", "", log_text.lower()).strip()
            norm_log = re.sub(r"([a-z]{3,})[l1]$", r"\1", norm_log)
            is_new_log = log_text != self.last_log_text and norm_log != self._last_norm_log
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
            elif "aurora veil made" in low and "opposing" not in low:
                self.own_side_conditions.add("Aurora Veil")
            elif "aurora veil wore off" in low and "opposing" not in low:
                self.own_side_conditions.discard("Aurora Veil")
            elif "mega evolved" in low or "reacting to" in low:
                if "opposing" not in low:
                    for sp in self.own_actives:
                        if sp in low or self.own_by_id[sp].can_mega:
                            self.own_mega_used = True
                            self.own_mega_species = f"{sp}mega"
                            break

            # Clear opponent boosts if opponent withdrew a Pokémon ("<Trainer> withdrew Latios!")
            if "withdrew" in low:
                for sp in list(self.opp_boosts.keys()):
                    if self._species_in_text(sp, low):
                        self.opp_boosts.pop(sp, None)

            # Parse stat stage boosts/drops (Weak Armor, Weakness Policy, Intimidate, Aqua Step, etc.)
            self._parse_stat_changes_from_log(t_s, log_text)

            # Detect battle outcome ("You defeated ..." / "You lost to ...") so post-win
            # mission popups or victory screens never trigger bogus recommendations.
            if self.in_battle and re.search(r"\byou\s+(?:defeat\w*|lost|lose)\b", low):
                self.battle_over = True

            # Detect opponent send-outs ("<Trainer> sent out Espeon and Vaporeon!")
            m_sent = re.search(r"sent\s+out\s+(.+)", log_text, re.IGNORECASE)
            if m_sent:
                tail = m_sent.group(1)
                for chunk in re.split(r"\band\b|,", tail, flags=re.IGNORECASE):
                    tok = to_id(chunk)
                    if not tok:
                        continue
                    sp_m = self._match_enemy_species(tok)
                    if not sp_m and len(tok) >= 4 and tok[-1] in ("l", "1", "i"):
                        sp_m = self._match_enemy_species(tok[:-1])
                    if sp_m:
                        self._record_opp_confirmed(sp_m)

            # Detect opponent move reveals: "The opposing <Mon> used <Move>!"
            m_opp_use = re.search(r"opposing\s+([A-Za-z0-9\-'. ]+?)\s+used\s+([A-Za-z0-9\-'. ]+)", log_text, re.IGNORECASE)
            if m_opp_use:
                sp_raw = to_id(m_opp_use.group(1))
                mv_match = self._match_move_id(m_opp_use.group(2), self.move_names_by_id)
                sp_match = self._match_enemy_species(sp_raw)
                if sp_match:
                    self._record_opp_confirmed(sp_match)
                if sp_match and mv_match:
                    mvs = self.opp_revealed_moves.setdefault(sp_match, [])
                    canon_mv = self.move_names_by_id[mv_match]
                    if canon_mv not in mvs and len(mvs) < 4:
                        mvs.append(canon_mv)
            elif "opposing" not in low:
                # Detect own Choice-item move lock: "<Mon> used <Move>!"
                m_own_use = re.search(r"([A-Za-z0-9\-'. ]+?)\s+used\s+([A-Za-z0-9\-'. ]+)", log_text, re.IGNORECASE)
                if m_own_use:
                    sp_raw = to_id(m_own_use.group(1))
                    actor_id = None
                    for sp in self.own_actives:
                        if sp == sp_raw or sp in sp_raw or difflib.SequenceMatcher(None, sp_raw, sp).ratio() >= 0.72:
                            actor_id = sp
                            break
                    if actor_id and actor_id in self.own_by_id and self.own_by_id[actor_id].is_choice_item:
                        spec = self.own_by_id[actor_id]
                        mv_match = self._match_move_id(m_own_use.group(2), spec.move_ids)
                        if mv_match and self.own_choice_locked_move.get(actor_id) != mv_match:
                            self.own_choice_locked_move[actor_id] = mv_match
                            mv_disp = self.move_names_by_id.get(mv_match, mv_match)
                            self._add_event(t_s, "choice", f"{spec.species} Choice-locked on {mv_disp}")

            # Detect faints: "<Mon> fainted!" (supports base names like "Indeedee" -> "indeedeef")
            if "fainted" in low:
                is_opp = "opposing" in low
                if is_opp:
                    opp_pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
                    for sp in opp_pool:
                        if self._species_in_text(sp, low):
                            self.opp_fainted.add(sp)
                            self.opp_hp[sp] = 0
                            self.opp_boosts.pop(sp, None)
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

        for pop in popups:
            pkey = str(pop.get("key") or pop.get("text") or "")
            if not pkey or pkey in self.last_popup_keys:
                continue
            txt = str(pop.get("text") or "")
            low = txt.lower()
            # Filter out transient menu-fade OCR artifacts (e.g. "Battle Info Blizzard 18", "1", "T")
            if sum(ch.isalpha() for ch in txt) < 4 or "battle info" in low or "move info" in low:
                continue
            self.last_popup_keys.add(pkey)
            self._add_event(t_s, "popup", txt)
            is_opp = bool(pop.get("is_opponent"))
            # Detect own Mega Froslass Snow Warning popup -> marks Mega Evolution used!
            if not is_opp and "froslass" in low and "snow warning" in low:
                self.own_mega_used = True
                self.own_mega_species = "froslassmega"
                self.weather = "Snow"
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

            if is_opp:
                # Parse "<Species>'s <Ability/Item>" (strip trailing OCR digits like "Weak Armor 2")
                m_pop = re.match(r"([A-Za-z0-9\-'. ]+?)'?\s*s\s+(.+)", txt, re.IGNORECASE)
                if m_pop:
                    sp_m = self._match_enemy_species(to_id(m_pop.group(1)))
                    raw_val = re.sub(r"[\d=]+$", "", m_pop.group(2)).strip()
                    val_id = to_id(raw_val)
                    if sp_m:
                        self._record_opp_confirmed(sp_m)
                        if val_id in self.ability_names_by_id:
                            self.opp_revealed_ability[sp_m] = self.ability_names_by_id[val_id]
                        elif val_id in self.item_names_by_id:
                            self.opp_revealed_item[sp_m] = self.item_names_by_id[val_id]
                        # Fallback trigger for Weakness Policy & Weak Armor popups (deduped against logs!)
                        if "weaknesspolicy" in val_id:
                            self.opp_revealed_item[sp_m] = "Weakness Policy"
                            self._apply_boost(t_s, True, sp_m, "atk", 2)
                            self._apply_boost(t_s, True, sp_m, "spa", 2)
                        elif "weakarmor" in val_id:
                            self.opp_revealed_ability[sp_m] = "Weak Armor"
                            self._apply_boost(t_s, True, sp_m, "def", -1)
                            self._apply_boost(t_s, True, sp_m, "spe", 2)

    def _match_enemy_species(self, raw_id: str) -> str | None:
        pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"]))
        if raw_id in pool:
            return raw_id
        for sp in pool:
            if self._base_species_token(sp) == raw_id:
                return sp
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
            "own_actives": [
                {
                    "species_id": sp,
                    "species": self.own_by_id[sp].species if sp in self.own_by_id else sp.title(),
                    "hp": self.own_hp.get(sp, (0, 0))[0],
                    "max_hp": self.own_hp.get(sp, (0, 0))[1],
                    "mega": self.own_mega_species is not None and self.own_mega_species.startswith(sp),
                    "item": self.own_by_id[sp].item if sp in self.own_by_id else "",
                    "choice_locked_move": self.own_choice_locked_move.get(sp),
                    "boosts": dict(self.own_boosts.get(sp, {})),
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
                    "boosts": dict(self.opp_boosts.get(sp, {})),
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
                    "boosts": dict(self.opp_boosts.get(sp, {})),
                    "moves": self.opp_revealed_moves.get(sp, []),
                }
                for sp in self.enemy_team
            ],
            "own_mega_used": self.own_mega_used,
            "weather": self.weather,
            "terrain": self.terrain,
            "own_side_conditions": sorted(self.own_side_conditions),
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
        self.model = NativeSlotPolicyV2(
            self.layout,
            at,
            slot_size,
            width=int(mcfg.get("width", 256)),
            cond_dim=int(mcfg.get("cond_dim", 64)),
        ).to(self.device).eval()
        self.model.load_state_dict(raw["model"], strict=True)
        self.model_sha256 = str(raw.get("model_sha256") or self.ckpt_sha256)
        self._action_space = ChampionsActionSpace()

    def _open_session(self, packed_team: str):
        if self._use_native_pikapro:
            from pikapro.rl import ChannelSession

            return ChannelSession(FORMAT, masks="joint", username="CalmMindVGC", team=packed_team)
        return ShowdownChannelSession(REGULATION.doubles_format, masks="joint", username="CalmMindVGC", team=packed_team)

    def _format_human_command(
        self,
        cmd: str,
        phase: str,
        own_specs: list[OwnMonSpec],
        brought_specs: list[OwnMonSpec],
        own_actives: list[OwnMonSpec],
        opp_actives: list[str],
    ) -> str:
        if cmd.startswith("team "):
            digits = [int(ch) - 1 for ch in cmd[5:].strip() if ch.isdigit()]
            names = [own_specs[i].species for i in digits if 0 <= i < len(own_specs)]
            if len(names) >= 4:
                return f"Leads: {names[0]} + {names[1]}  |  Back: {names[2]}, {names[3]}"
            return "Bring: " + ", ".join(names)

        opp_names = [self.dex["species"].get(sp, {}).get("name", sp.title()) for sp in opp_actives]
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
                mv_idx = int(toks[1]) - 1
                mv_name = actor.moves[mv_idx] if (actor and 0 <= mv_idx < len(actor.moves)) else f"Move {toks[1]}"
                mega_tag = "[MEGA] " if "mega" in toks[2:] else ""
                tgt_str = ""
                for tok in toks[2:]:
                    if tok in ("+1", "1"):
                        tgt_str = f" → {opp_names[0]}" if len(opp_names) >= 1 else " → Opp L"
                    elif tok in ("+2", "2"):
                        tgt_str = f" → {opp_names[1]}" if len(opp_names) >= 2 else " → Opp R"
                    elif tok == "-1":
                        tgt_str = f" → {own_actives[0].species}" if len(own_actives) >= 1 else " → Ally L"
                    elif tok == "-2":
                        tgt_str = f" → {own_actives[1].species}" if len(own_actives) >= 2 else " → Ally R"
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
        own_act_specs: list[OwnMonSpec] = []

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
        else:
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
                    if mem.own_mega_species and mem.own_mega_species.startswith(m.species_id):
                        mega_name = self.dex["species"].get(mem.own_mega_species, {}).get("name", f"{m.species}-Mega")
                        lines.append(f"|detailschange|{slot_lbl}: {m.species}|{mega_name}, L50|")
                        lines.append(f"|-mega|{slot_lbl}: {m.species}|{m.species}|{m.item}")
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
                if mem.opp_mega_species and mem.opp_mega_species.startswith(sp):
                    mega_name = self.dex["species"].get(mem.opp_mega_species, {}).get("name", f"{sp_name}-Mega")
                    lines.append(f"|detailschange|{slot_lbl}: {sp_name}|{mega_name}, L50|")
                    lines.append(f"|-mega|{slot_lbl}: {sp_name}|{sp_name}|")
                if sp in mem.opp_revealed_ability:
                    lines.append(f"|-ability|{slot_lbl}: {sp_name}|{mem.opp_revealed_ability[sp]}")
                if sp in mem.opp_revealed_item:
                    lines.append(f"|-item|{slot_lbl}: {sp_name}|{mem.opp_revealed_item[sp]}")
                for st_k, st_v in sorted(mem.opp_boosts.get(sp, {}).items()):
                    if st_v > 0:
                        lines.append(f"|-boost|{slot_lbl}: {sp_name}|{st_k}|{st_v}")
                    elif st_v < 0:
                        lines.append(f"|-unboost|{slot_lbl}: {sp_name}|{st_k}|{-st_v}")
                for mv in mem.opp_revealed_moves.get(sp, []):
                    lines.append(f"|move|{slot_lbl}: {sp_name}|{mv}|p1a: {own_act_specs[0].species}")

            # Feed active field state (weather, terrain, screens, Tailwind, Trick Room)
            if mem.weather:
                lines.append(f"|-weather|{mem.weather}")
            if mem.terrain:
                lines.append(f"|-fieldstart|move: {mem.terrain}")
            if mem.trick_room:
                lines.append("|-fieldstart|move: Trick Room")
            for sc in sorted(mem.own_side_conditions):
                lines.append(f"|-sidestart|p1: CalmMindVGC|move: {sc}")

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
                    "item": m.item_id,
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
                                ),
                            }
                            for mv in m.moves
                        ]
                    }
                    if m.can_mega and not mem.own_mega_used:
                        entry["canMegaEvo"] = True
                    active_req.append(entry)
                req = {
                    "active": active_req,
                    "side": {"name": "CalmMindVGC", "id": "p1", "pokemon": side_pokes},
                    "rqid": max(2, mem.turn + 1),
                }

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

        obs = self.layout.encode(sess.obs, sess.view)
        mask = sess.mask.copy()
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
        ranked_legal = legal_indices[np.argsort(-probs[legal_indices])][:top_k]

        candidates = []
        for idx in ranked_legal:
            act_idx = int(idx)
            raw_cmd = self._action_space.format_choice(act_idx)
            human = self._format_human_command(
                raw_cmd, phase, own_specs, brought_specs, own_act_specs, mem.opp_actives
            )
            candidates.append({
                "command": raw_cmd,
                "human": human,
                "prob": round(float(probs[act_idx]), 4),
            })

        return {
            "ok": True,
            "phase": phase,
            "turn": mem.turn,
            "value": round(val, 4),
            "win_prob_pct": round(50.0 * (val + 1.0), 1),
            "legal_actions": int(mask.sum()),
            "candidates": candidates,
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
