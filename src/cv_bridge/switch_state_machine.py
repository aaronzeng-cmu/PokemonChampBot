"""Single-owner deterministic 4-physical-slot battle state machine for Switch 1.3.0.

Implements Steps 2 & 3 of the Switch vision roadmap:
- Wraps existing perception detectors into immutable timestamped ``FrameObservation`` records
  with per-slot provenance and physical card visibility.
- Keeps Ally A (0), Ally B (1), Opp A (0), and Opp B (1) at fixed physical indices with explicit
  slot states: ``UNINITIALIZED``, ``OCCUPIED``, ``OCCLUDED``, ``CONFIRMED_VACANT``, and
  ``HIDDEN_COMMANDER``.
- Requires positive evidence for switch, faint, vacancy, replacement, or battle reset.
  Preserves occupant identity, HP, Choice locks, boosts, and turns-on-field across transient
  card/OCR dropouts (e.g. ``1/51``, ``64/99``, ``15/151``, or ``None/None``).
- Separates physical screen (e.g. ``PARTY_SCREEN``) from choice reason
  (``VOLUNTARY_SWITCH_MENU`` vs ``FORCE_SWITCH`` vs ``TURN_DECISION`` vs ``TEAM_PREVIEW``).
- Binds advice to ``(battle_index, turn, decision_rev, choice_reason, slot_signature)``,
  expires obsolete advice on ``ANIMATION`` / ``RESULTS`` / battle reset, and emits explicit
  ``pending`` states when missing evidence could change the legal command.
- Tracks real Pokémon Champions move PP (dex-seeded, battle-log decremented, and
  party-summary ``Moves & More`` verified when observed).
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import cv2
import numpy as np

from src.cv_bridge.field_events import (
    DEFAULT_TURNS,
    LIGHT_CLAY_TURNS,
    FieldChange,
    FieldEvent,
    FieldTracker,
    normalize_banner,
    normalize_log,
    normalize_popup,
)
from src.cv_bridge.perception import PerceptionModule
from src.cv_bridge.switch_live_advisor import (
    OwnMonSpec,
    SwitchBattleMemory,
    is_mega_form_of,
    read_switch_field_banner,
    read_switch_teampreview_selections,
    to_id,
)

SlotStatus = Literal[
    "UNINITIALIZED",
    "OCCUPIED",
    "OCCLUDED",
    "CONFIRMED_VACANT",
    "HIDDEN_COMMANDER",
]

ChoiceReason = Literal[
    "NONE",
    "TEAM_PREVIEW",
    "TURN_DECISION",
    "VOLUNTARY_SWITCH_MENU",
    "FORCE_SWITCH",
]

AdviceStatus = Literal["idle", "ready", "pending", "expired"]

# Consecutive agreeing frames needed before a 9-15 point opponent HP change inside one decision
# window replaces the current value (about 1 s at the live 3 Hz cadence).
OPP_HP_CONFIRM_FRAMES = 3

# Without a battle-log line since the last menu frame, a return to the command menu starts a new turn
# only after this many seconds (real turns take far longer; menu misreads last 1-3 s).
TURN_ADVANCE_NO_LOG_GAP_S = 8.0

# Words that real battle-log lines contain. A new "log" line counts as proof that the turn resolved
# only if one of its words (or a Pokemon name on the field or in the roster) matches: Dec 8 23:25 B5
# the move-info panel was read as the log "Ui Cvciy", which advanced the turn while the player was
# still choosing and turned the advice from Fake Out into Flare Blitz.
_BATTLE_LOG_WORDS = frozenset({
    "used", "opposing", "fainted", "effective", "protected", "itself", "restored", "fell", "rose", "sharply",
    "harshly", "severely", "drastically", "sent", "withdrew", "come", "back", "went", "terrain", "grass",
    "grew", "rain", "started", "stopped", "sunlight", "harsh", "snow", "snowing", "sandstorm", "hail",
    "tailwind", "blowing", "petered", "twisted", "dimensions", "weird", "weirdness", "battlefield", "hurt",
    "damaged", "recoil", "flinched", "failed", "missed", "avoided", "critical", "encore", "taunt",
    "disabled", "burned", "burn", "paralyzed", "poisoned", "badly", "asleep", "woke", "frozen", "thawed",
    "confused", "confusion", "trapped", "freed", "mega", "evolved", "evolution", "reacting", "stats",
    "attack", "defense", "speed", "lowered", "returned", "normal", "fairy", "aura", "radiating", "traced",
    "swapped", "abilities", "light", "screen", "reflect", "aurora", "veil", "wore", "ended", "disappeared",
    "subsided", "kicked", "current", "mist", "swirled", "stronger", "against", "physical", "special",
    "moves", "berry", "leftovers", "sitrus", "item", "knocked", "affect", "doesn", "immune", "unable",
    "move", "loafing", "heal", "healed", "drained", "sapped", "seeded", "trainer", "battle", "fight",
    "switched", "pokemon", "hit", "times", "landed", "spikes", "rocks", "stealth", "pointed", "stones",
    "flew", "behind", "protect", "substitute", "decoy", "perish", "song", "count", "intimidate",
    "defeated", "rank", "master",
})

# Menu-panel text that OCR can pick up where the battle log is read. Battle messages never contain these
# words. Dec 13 23:06 T1: Move Info's footer "Terminology  B Close" counted as a log line because "close" is
# in Close Combat, and the next command menu started a phantom turn that re-issued the same move.
_MENU_PANEL_WORDS = frozenset({"terminology", "category", "accuracy", "info", "cancel"})
# Button labels that are also words of move names; a real use of the move says "used" as well.
_MENU_BUTTON_WORDS = frozenset({"close", "back", "cancel", "info"})

# A new turn's first decision waits (at most this long after the menu opened) until every ally on the
# field has an HP reading from this turn's menu. Dec 7 21:00 B1 T8: EasyOCR read Rillaboom "72/72",
# the max did not match 207, the HP was dropped and the play went out on last turn's 207/207.
OWN_HP_FRESH_WAIT_S = 1.5

# Frames on which an opponent HP plate must show the same name over the same species before that name
# is learned as a nickname (one frame is enough when it matches a pending "sent out" name).
OPP_PLATE_NICK_VOTES = 2

_PIVOT_MOVES = frozenset({
    "uturn",
    "voltswitch",
    "flipturn",
    "partingshot",
    "batonpass",
    "chillyreception",
    "shedtail",
    "teleport",
})

# Switch 1.3.0 "Moves & More" PP rows on the voluntary Party screen (1920x1080)
_PARTY_MOVE_PP_ROWS: tuple[tuple[int, int, int, int], ...] = (
    (1220, 270, 185, 62),
    (1220, 380, 185, 62),
    (1220, 490, 185, 62),
    (1220, 600, 185, 62),
)
_PARTY_PP_RE = re.compile(r"(\d{1,2})\s*[/|I]\s*(\d{1,2})")


def champions_max_pp(base_pp: int, move_id: str = "") -> int:
    """Return Pokémon Champions 1.3.0 max PP from Showdown base move PP.

    Observed on Switch 1.3.0 Moves & More screens: Protect/Detect -> 8,
    base 5 -> 8 (Close Combat/Blizzard), base 10 -> 12 (Rock Slide/Fake Out/High Horsepower/Heat Wave),
    base 15 -> 16 (Dire Claw/Wood Hammer/Shadow Ball), base 20+ -> unchanged (Grassy Glide/Aurora Veil 20/20).
    """
    if move_id in ("protect", "detect", "kingsshield", "spikyshield", "banefulbunker", "obstruct", "silktrap", "burningbulwark"):
        return 8
    bp = max(1, int(base_pp))
    if bp <= 1:
        return 1
    if bp <= 5:
        return 8
    if bp <= 10:
        return 12
    if bp <= 15:
        return 16
    return bp


def detect_ally_card_present(perc: PerceptionModule, frame: np.ndarray, slot_index: int) -> bool:
    """Check whether the Switch indigo/blue ally HUD header card is physically drawn."""
    key = "player_active_name_slot_a" if slot_index == 0 else "player_active_name_slot_b"
    crop = perc._crop_region(frame, key) if hasattr(perc, "_crop_region") else None
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    blue_purple = (
        (hsv[:, :, 0] >= 100)
        & (hsv[:, :, 0] <= 150)
        & (hsv[:, :, 1] >= 55)
        & (hsv[:, :, 2] >= 55)
    )
    return float(blue_purple.mean()) >= 0.25


def detect_opp_card_present(perc: PerceptionModule, frame: np.ndarray, slot_index: int) -> bool:
    """Check whether the Switch magenta opponent HUD header card is physically drawn."""
    key = "opp_active_name_slot_a" if slot_index == 0 else "opp_active_name_slot_b"
    crop = perc._crop_region(frame, key) if hasattr(perc, "_crop_region") else None
    if crop is None or crop.size == 0 or crop.ndim != 3:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mag = (
        (hsv[:, :, 0] >= 125)
        & (hsv[:, :, 0] <= 175)
        & (hsv[:, :, 1] >= 75)
        & (hsv[:, :, 2] >= 65)
    )
    return float(mag.mean()) >= 0.25


def detect_party_back_button(frame: np.ndarray) -> bool:
    """Detect bottom-right 'B Back' prompt on Switch 1.3.0 party screen (absent on forced switch)."""
    h, w = frame.shape[:2]
    if h < 100 or w < 100:
        return False
    x1, y1 = int(1750 * w / 1920), int(1005 * h / 1080)
    x2, y2 = int(1905 * w / 1920), int(1060 * h / 1080)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.ndim != 3:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] <= 45) & (hsv[:, :, 2] >= 200)
    return float(white.mean()) >= 0.06


def read_party_selected_move_pp(
    perc: PerceptionModule,
    frame: np.ndarray,
    selected_spec: OwnMonSpec | None,
) -> dict[str, tuple[int, int]]:
    """Read visible current/max PP from Switch 1.3.0 voluntary party 'Moves & More' panel."""
    if selected_spec is None or not getattr(perc, "ocr_enabled", False):
        return {}
    h, w = frame.shape[:2]
    if h < 720 or w < 1280:
        return {}
    # Confirm Moves & More tab is highlighted lime (x=740..1040, y=95..155)
    tab = frame[int(95 * h / 1080) : int(155 * h / 1080), int(740 * w / 1920) : int(1040 * w / 1920)]
    if tab.size == 0:
        return {}
    hsv = cv2.cvtColor(tab, cv2.COLOR_BGR2HSV)
    lime = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 65) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 160)
    if float(lime.mean()) < 0.20:
        return {}
    out: dict[str, tuple[int, int]] = {}
    for mv_idx, (rx, ry, rw, rh) in enumerate(_PARTY_MOVE_PP_ROWS):
        if mv_idx >= len(selected_spec.move_ids):
            break
        x1, y1 = int(rx * w / 1920), int(ry * h / 1080)
        x2, y2 = int((rx + rw) * w / 1920), int((ry + rh) * h / 1080)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        txt = perc._ocr_crop(crop) or ""
        m = _PARTY_PP_RE.search(txt)
        if m:
            cur_pp, max_pp = int(m.group(1)), int(m.group(2))
            if 1 <= max_pp <= 64 and 0 <= cur_pp <= max_pp:
                out[selected_spec.move_ids[mv_idx]] = (cur_pp, max_pp)
    return out


def detect_party_row_active(frame: np.ndarray, row_index: int) -> bool | None:
    """Detect whether left party row ``row_index`` (1..4) has the bright white ACTIVE card backdrop.

    Samples the sprite-free left white diagonal ribbon (``x=62..110``) plus the right sprite
    backdrop (``x=425..555``). Measured on Switch 1.3.0 party screens (including large grey
    Pokémon like Registeel that occlude the right backdrop down to 0.202): active alive cards
    read ``left_white`` 0.300–0.562 vs bench/fainted cards 0.015–0.088.
    """
    h, w = frame.shape[:2]
    if h < 720 or w < 1280 or row_index not in (1, 2, 3, 4):
        return None
    row_ys = ((220, 320), (345, 445), (470, 570), (595, 695))
    y1, y2 = row_ys[row_index - 1]
    ry1, ry2 = int((y1 + 12) * h / 1080), int((y2 - 12) * h / 1080)
    left_crop = frame[ry1:ry2, int(62 * w / 1920) : int(110 * w / 1920)]
    right_crop = frame[ry1:ry2, int(425 * w / 1920) : int(555 * w / 1920)]
    if left_crop.size == 0 or right_crop.size == 0 or left_crop.ndim != 3:
        return None
    hl = cv2.cvtColor(left_crop, cv2.COLOR_BGR2HSV)
    hr = cv2.cvtColor(right_crop, cv2.COLOR_BGR2HSV)
    left_white = float(((hl[:, :, 1] <= 45) & (hl[:, :, 2] >= 200)).mean())
    right_white = float(((hr[:, :, 1] <= 45) & (hr[:, :, 2] >= 200)).mean())
    return left_white >= 0.22 or right_white >= 0.28


def detect_party_opp_fainted_indices(
    frame: np.ndarray,
    *,
    opp_hp_percents: dict[int, int] | None = None,
) -> list[int]:
    """Detect 0-based opponent team indices (0..5) shown fainted on the right side of PARTY_SCREEN.

    Uses the exact opponent card rows ``card_ys`` aligned with :func:`detect_party_opp_hp_percents`.
    Measured across 24 real Switch 1.3.0 party screens: truly fainted cards read ``pink`` 0.02–0.10,
    ``dark`` 0.63–0.79, and have NO live colored HP bar; alive/unbrought cards read ``pink >= 0.37``,
    ``dark <= 0.30`` (and notification banners like "The Pokémon can't be switched out!" darkening
    row 5 to ``pink=0.17, dark=0.46`` still retain a live green HP bar in ``opp_hp_percents``).
    """
    h, w = frame.shape[:2]
    if h < 720 or w < 1280:
        return []
    live_hps = opp_hp_percents if opp_hp_percents is not None else detect_party_opp_hp_percents(frame)
    card_ys = ((228, 342), (354, 468), (480, 594), (606, 722), (732, 846), (858, 972))
    fainted: list[int] = []
    for idx, (y1, y2) in enumerate(card_ys):
        if idx in live_hps:
            continue
        crop = frame[
            int((y1 + 8) * h / 1080) : int((y2 - 8) * h / 1080),
            int(1555 * w / 1920) : int(1855 * w / 1920),
        ]
        if crop.size == 0 or crop.ndim != 3:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pink = ((hsv[:, :, 0] >= 145) | (hsv[:, :, 0] <= 10)) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 110)
        dark = hsv[:, :, 2] <= 90
        if float(pink.mean()) < 0.14 and float(dark.mean()) >= 0.55:
            fainted.append(idx)
    return fainted


def detect_party_opp_hp_percents(frame: np.ndarray) -> dict[int, int]:
    """Read live HP% (1..100) from revealed alive opponent HP bars on the right column of PARTY_SCREEN.

    On Switch 1.3.0 ``FORCE_SWITCH`` / ``PARTY_SCREEN``, each revealed alive opponent row draws an
    exact HP bar + percentage in the bottom-right corner of its card. Reading these bars prevents
    ``FORCE_SWITCH`` decisions from acting on stale pre-turn opponent HP (e.g. 2026-12-06 10:24 T2
    where Sneasler was 48% and Incineroar was 70% after Blizzard + Flare Blitz recoil).
    """
    h, w = frame.shape[:2]
    if h < 720 or w < 1280:
        return {}
    card_ys = ((228, 342), (354, 468), (480, 594), (606, 722), (732, 846), (858, 972))
    x1 = int(1734 * w / 1920)
    x2 = int(1846 * w / 1920)
    out: dict[int, int] = {}
    for idx, (y1, _y2) in enumerate(card_ys):
        by1 = int((y1 + 94) * h / 1080)
        by2 = int((y1 + 108) * h / 1080)
        bar = frame[by1:by2, x1:x2]
        if bar.size == 0 or bar.ndim != 3:
            continue
        bhsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
        fill = (bhsv[:, :, 1] >= 110) & (bhsv[:, :, 2] >= 130) & (
            ((bhsv[:, :, 0] >= 15) & (bhsv[:, :, 0] <= 85))
            | (bhsv[:, :, 0] <= 12)
            | (bhsv[:, :, 0] >= 170)
        )
        trough = (bhsv[:, :, 2] <= 95) & (bhsv[:, :, 1] <= 90)
        bar_present = (fill | trough).mean(axis=0) > 0.35
        min_cols = max(25, int(bar.shape[1] * 0.52))
        if int(bar_present.sum()) < min_cols:
            continue
        xs = np.flatnonzero(bar_present)
        bx0, bx1 = int(xs[0]), int(xs[-1]) + 1
        fill_cols = fill[:, bx0:bx1].mean(axis=0) > 0.25
        pct = int(round(100.0 * float(fill_cols.mean())))
        if 1 <= pct <= 100:
            out[idx] = pct
    return out


def _detect_highlighted_party_row(frame: np.ndarray) -> int | None:
    """Return 1-based highlighted party row (1..4) via bright lime card border on left column."""
    h, w = frame.shape[:2]
    if h < 720 or w < 1280:
        return None
    row_ys = ((215, 325), (340, 450), (465, 575), (590, 700))
    best_row, best_frac = None, 0.0
    for idx, (y1, y2) in enumerate(row_ys, start=1):
        crop = frame[int(y1 * h / 1080) : int(y2 * h / 1080), int(45 * w / 1920) : int(240 * w / 1920)]
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lime = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 65) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 160)
        frac = float(lime.mean())
        if frac > best_frac:
            best_frac = frac
            best_row = idx
    return best_row if best_frac >= 0.12 else None


@dataclass(frozen=True)
class SlotObservation:
    slot_index: int
    side: Literal["own", "opp"]
    species_id: str
    raw_species_id: str
    name: str | None
    hp: int | None
    max_hp: int | None
    hp_percent: float | None
    hp_bar_percent: float | None
    hp_source: str
    species_confidence: float
    species_confidence_kind: str
    card_present: bool
    # Raw OCR of an opponent HP plate's name: the nickname when the trainer gave one ("Mothra").
    name_text: str | None = None


@dataclass(frozen=True)
class PartyRowObservation:
    slot_index: int  # 1..4
    species_id: str
    hp: int
    max_hp: int
    is_active_card: bool | None = None


@dataclass(frozen=True)
class FrameObservation:
    t_s: float
    physical_screen: str
    state_confidence: float
    template_match: str
    own_slots: tuple[SlotObservation | None, SlotObservation | None] = (None, None)
    opp_slots: tuple[SlotObservation | None, SlotObservation | None] = (None, None)
    tp_ally_slots: list[str] | None = None
    tp_enemy_slots: list[str] | None = None
    tp_own_selected: list[str] | None = None
    tp_selected_count: int | None = None
    party_rows: list[PartyRowObservation] = field(default_factory=list)
    party_has_back_button: bool = False
    party_move_pp: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)
    party_opp_fainted_indices: list[int] = field(default_factory=list)
    party_opp_hp_percents: dict[int, int] = field(default_factory=dict)
    log_text: str | None = None
    popups: list[dict[str, Any]] = field(default_factory=list)
    field_banner: dict[str, Any] | None = None
    communicating: bool = False


@dataclass
class PhysicalSlot:
    slot_index: int
    side: Literal["own", "opp"]
    status: SlotStatus = "UNINITIALIZED"
    species_id: str | None = None
    raw_species_id: str | None = None
    last_seen_t_s: float = -1e9
    vacant_reason: str | None = None
    pending_hp_jump: tuple[int, float] | None = None

    @property
    def has_occupant(self) -> bool:
        return self.species_id is not None and self.status in ("OCCUPIED", "OCCLUDED", "HIDDEN_COMMANDER")


@dataclass(frozen=True)
class DecisionSnapshot:
    battle_index: int
    turn: int
    decision_rev: int
    physical_screen: str
    choice_reason: ChoiceReason
    advice_status: AdviceStatus
    pending_reason: str | None = None
    resolving_menu: str | None = None
    revision_reason: str | None = None
    should_recommend: bool = False
    clear_advice: bool = False
    recommend_phase: str | None = None
    acting_slots: tuple[str, ...] = ()
    slot_signature: tuple[Any, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "battle_index": self.battle_index,
            "turn": self.turn,
            "decision_rev": self.decision_rev,
            "physical_screen": self.physical_screen,
            "choice_reason": self.choice_reason,
            "advice_status": self.advice_status,
            "pending_reason": self.pending_reason,
            "resolving_menu": self.resolving_menu,
            "revision_reason": self.revision_reason,
            "acting_slots": list(self.acting_slots),
        }


def _slot_obs_from_dict(
    idx: int,
    side: Literal["own", "opp"],
    raw: dict[str, Any] | None,
    *,
    card_present: bool,
) -> SlotObservation:
    d = raw or {}
    sp = str(d.get("species_id") or "unknown")
    raw_sp = str(d.get("raw_species_id") or sp)
    return SlotObservation(
        slot_index=idx,
        side=side,
        species_id=sp,
        raw_species_id=raw_sp,
        name=str(d["name"]) if d.get("name") else None,
        hp=int(d["hp"]) if d.get("hp") is not None else None,
        max_hp=int(d["max_hp"]) if d.get("max_hp") is not None else None,
        hp_percent=float(d["hp_percent"]) if d.get("hp_percent") is not None else None,
        hp_bar_percent=float(d["hp_bar_percent"]) if d.get("hp_bar_percent") is not None else None,
        hp_source=str(d.get("hp_source") or "unavailable"),
        species_confidence=float(d.get("species_confidence") or 0.0),
        species_confidence_kind=str(d.get("species_confidence_kind") or "unavailable"),
        card_present=card_present,
        name_text=str(d["name_text"]) if d.get("name_text") else None,
    )


def refresh_decision_evidence(perc: PerceptionModule, frame: np.ndarray, obs: FrameObservation) -> FrameObservation:
    """Read additional evidence only on the relevant screens, shared by replay and live play."""
    if obs.physical_screen in ("ANIMATION", "UNKNOWN"):
        return replace(obs, communicating=perc.has_communication_message(frame))
    if obs.physical_screen == "TURN_DECISION":
        slots = list(obs.own_slots)
        for i, slot in enumerate(slots):
            if slot and slot.card_present and slot.hp is None and slot.hp_source == "unavailable":
                fraction = perc.read_missing_ally_fraction(frame, i)
                if fraction and 0 < fraction[1] <= 450 and 0 <= fraction[0] <= fraction[1]:
                    cur, mx = fraction
                    slots[i] = replace(slot, hp=cur, max_hp=mx, hp_percent=100 * cur / mx,
                                       hp_source="ally_native_fraction")
        return replace(obs, own_slots=tuple(slots))
    return obs


def extract_frame_observation(
    frame: np.ndarray,
    t_s: float,
    perc: PerceptionModule,
    own_specs: list[OwnMonSpec],
    *,
    in_battle: bool = False,
    has_enemy_team: bool = False,
    battle_over: bool = False,
    need_midturn_seed: bool = False,
    voted_tp_ally: list[str] | None = None,
    brought_size: int = 4,
) -> FrameObservation:
    """Run existing Switch detectors once and package into an immutable ``FrameObservation``.

    ``brought_size`` is how many Pokémon the team preview asks for: 4 in Doubles, 3 in Singles.
    """
    res = perc.perceive(frame)
    raw_state = res.state
    physical_screen = "PARTY_SCREEN" if raw_state == "FORCE_SWITCH" else raw_state
    ocr = res.ocr if isinstance(res.ocr, dict) else {}

    own_slots: tuple[SlotObservation | None, SlotObservation | None] = (None, None)
    opp_slots: tuple[SlotObservation | None, SlotObservation | None] = (None, None)
    tp_ally: list[str] | None = None
    tp_enemy: list[str] | None = None
    tp_own_sel: list[str] | None = None
    tp_selected_count: int | None = None
    party_rows: list[PartyRowObservation] = []
    party_has_back = False
    party_move_pp: dict[str, dict[str, tuple[int, int]]] = {}
    party_opp_fainted_indices: list[int] = []
    party_opp_hp_percents: dict[int, int] = {}
    log_text: str | None = None
    popups: list[dict[str, Any]] = []
    field_banner: dict[str, Any] | None = None

    if physical_screen == "TEAM_PREVIEW":
        tp = perc.parse_team_preview(frame)
        tp_ally = list(tp.get("ally_team") or [])
        tp_enemy = list(tp.get("enemy_team") or [])
        tp_cnt = ocr.get("teampreview") if isinstance(ocr, dict) else None
        if isinstance(tp_cnt, dict) and tp_cnt.get("selected") is not None:
            tp_selected_count = int(tp_cnt["selected"])
        if tp_selected_count is None or tp_selected_count == brought_size:
            eff_ally = (
                voted_tp_ally
                if (voted_tp_ally and sum(1 for s in voted_tp_ally if s and s != "unknown") >= 4)
                else tp_ally
            )
            tp_own_sel = read_switch_teampreview_selections(
                perc, frame, own_specs, tp_ally_slots=eff_ally, count=brought_size
            )

    elif physical_screen == "TURN_DECISION" and not battle_over:
        oa_present = detect_ally_card_present(perc, frame, 0)
        ob_present = detect_ally_card_present(perc, frame, 1)
        pa_present = detect_opp_card_present(perc, frame, 0)
        pb_present = detect_opp_card_present(perc, frame, 1)
        own_slots = (
            _slot_obs_from_dict(0, "own", ocr.get("player_slot_a"), card_present=oa_present),
            _slot_obs_from_dict(1, "own", ocr.get("player_slot_b"), card_present=ob_present),
        )
        opp_slots = (
            _slot_obs_from_dict(0, "opp", ocr.get("opp_slot_a"), card_present=pa_present),
            _slot_obs_from_dict(1, "opp", ocr.get("opp_slot_b"), card_present=pb_present),
        )
        field_banner = read_switch_field_banner(perc, frame)

    elif physical_screen in ("MOVE_SELECTION", "TARGET_SELECTION") and not battle_over and need_midturn_seed:
        own_slots = (
            _slot_obs_from_dict(0, "own", ocr.get("player_slot_a"), card_present=True),
            _slot_obs_from_dict(1, "own", ocr.get("player_slot_b"), card_present=True),
        )
        opp_slots = (
            _slot_obs_from_dict(0, "opp", ocr.get("opp_slot_a"), card_present=True),
            _slot_obs_from_dict(1, "opp", ocr.get("opp_slot_b"), card_present=True),
        )

    elif physical_screen == "PARTY_SCREEN" and not battle_over:
        raw_rows = perc.read_party_slots(frame)
        raw_species = perc.read_party_species(frame)
        by_id = {m.species_id: m for m in own_specs}
        for row in raw_rows:
            s_idx = int(row["slot"])
            sp = raw_species.get(s_idx)
            if sp and sp in by_id:
                party_rows.append(
                    PartyRowObservation(
                        slot_index=s_idx,
                        species_id=sp,
                        hp=int(row["hp"]),
                        max_hp=int(row["max_hp"]),
                        is_active_card=detect_party_row_active(frame, s_idx),
                    )
                )
        party_has_back = detect_party_back_button(frame)
        party_opp_hp_percents = detect_party_opp_hp_percents(frame)
        party_opp_fainted_indices = detect_party_opp_fainted_indices(frame, opp_hp_percents=party_opp_hp_percents)
        hi_row = _detect_highlighted_party_row(frame)
        if hi_row is not None and hi_row in raw_species:
            hi_sp = raw_species[hi_row]
            if hi_sp in by_id:
                pp_map = read_party_selected_move_pp(perc, frame, by_id[hi_sp])
                if pp_map:
                    party_move_pp[hi_sp] = pp_map

    elif physical_screen == "ANIMATION" or (
        physical_screen == "UNKNOWN" and (in_battle or has_enemy_team) and not battle_over
    ):
        log_text = perc.read_battle_log(frame)
        popups = perc.read_ability_item_popups(frame)

    obs = FrameObservation(
        t_s=t_s,
        physical_screen=physical_screen,
        state_confidence=float(res.state_confidence),
        template_match=str(res.template_match),
        own_slots=own_slots,
        opp_slots=opp_slots,
        tp_ally_slots=tp_ally,
        tp_enemy_slots=tp_enemy,
        tp_own_selected=tp_own_sel,
        tp_selected_count=tp_selected_count,
        party_rows=party_rows,
        party_has_back_button=party_has_back,
        party_move_pp=party_move_pp,
        party_opp_fainted_indices=party_opp_fainted_indices,
        party_opp_hp_percents=party_opp_hp_percents,
        log_text=log_text,
        popups=popups,
        field_banner=field_banner,
    )
    return refresh_decision_evidence(perc, frame, obs)


class SwitchBattleStateMachine(SwitchBattleMemory):
    """Single-owner deterministic Switch 1.3.0 battle state machine with fixed 4 physical slots."""

    # Weather / terrain / Trick Room / screens / Tailwind come from the typed ``FieldTracker``
    # (src/cv_bridge/field_events.py). False restores the legacy string branches (A/B replay only).
    typed_field_events: bool = True
    # "doubles" or "singles" (Ranked Singles: bring 3, one Pokémon per side). Kept across battles; set at
    # each team preview by format detection, or fixed by the runner's --format.
    battle_format: str = "doubles"

    def set_battle_format(self, fmt: str) -> None:
        if fmt not in ("singles", "doubles"):
            raise ValueError(f"unknown battle format {fmt!r}")
        if fmt != self.battle_format:
            self.battle_format = fmt
            self._add_event(getattr(self, "_last_decision_t_s", 0.0), "format", f"Battle format: {fmt}")
        self._enforce_format_slots()

    def _singles(self) -> bool:
        return self.battle_format == "singles"

    def _brought_size(self) -> int:
        return 3 if self._singles() else 4

    def _enforce_format_slots(self) -> None:
        """Singles has one plate per side: yours at own slot 0, theirs at opp slot 1. The other two plate
        positions are empty by format (the Doubles reader sees phantoms there)."""
        if not self._singles() or not hasattr(self, "own_slots"):
            return
        for sl in (self.own_slots[1], self.opp_slots[0]):
            sl.species_id = None
            sl.raw_species_id = None
            sl.status = "CONFIRMED_VACANT"
            sl.vacant_reason = "singles"

    def _own_screen_turns(self) -> int:
        return LIGHT_CLAY_TURNS if any(m.item_id == "lightclay" for m in self.own_specs) else DEFAULT_TURNS

    def reset_battle(self) -> None:
        super().reset_battle()
        self.field_tracker = FieldTracker(own_screen_turns=self._own_screen_turns())
        self.own_slots: list[PhysicalSlot] = [
            PhysicalSlot(0, "own"),
            PhysicalSlot(1, "own"),
        ]
        self.opp_slots: list[PhysicalSlot] = [
            PhysicalSlot(0, "opp"),
            PhysicalSlot(1, "opp"),
        ]
        self.physical_screen: str = "UNKNOWN"
        self.choice_reason: ChoiceReason = "NONE"
        self.advice_status: AdviceStatus = "idle"
        self.pending_reason: str | None = None
        self.resolving_menu: str | None = None
        self.decision_rev: int = 0
        self._last_emitted_sig: tuple[Any, ...] | None = None
        self._published_play: tuple[Any, ...] | None = None
        self._last_decision_turn: int = -1
        self._last_decision_phase: str | None = None
        self._pending_pivot_species: set[str] = set()
        self._pending_unmatched_opp_faint_candidates: set[str] = set()
        self._last_own_recalled_slot: int | None = None
        self._own_fresh_entry: set[str] = set()
        self._anim_streak_count: int = 0
        self._saw_battle_log_since_decision: bool = False
        self._turn_entered_t_s: float = -1e9
        self._has_received_anim_since_decision: bool = False
        self._opp_hp_pending: dict[str, tuple[int, int]] = {}
        self._fs_partial_deferred_turn: int = -1
        # Turn on which each ally's HP was last read from the command menu, and when it was last read on a
        # party screen; a party reading with no battle-log line after it is as fresh (stale-HP gate).
        self._own_hp_read_turn: dict[str, int] = {}
        self._own_hp_party_t: dict[str, float] = {}
        self._own_hp_party_turn: dict[str, int] = {}
        self._last_new_log_t_s: float = -1e9
        # (plate name token, species) -> frames seen, for learning opponent nicknames from HP plates.
        self._opp_plate_votes: dict[tuple[str, str], int] = {}
        self.manual_overrides: dict[str, Any] = {}
        self.own_move_pp: dict[str, dict[str, tuple[int, int]]] = {}
        self.own_move_pp_provenance: dict[str, dict[str, str]] = {}
        self.own_disabled_moves: dict[str, set[str]] = {}
        self._init_move_pp()

    def _init_move_pp(self) -> None:
        self.own_move_pp = {}
        self.own_move_pp_provenance = {}
        self.own_disabled_moves = {}
        dex_moves = self.dex.get("moves", {})
        for m in self.own_specs:
            pp_d: dict[str, tuple[int, int]] = {}
            prov_d: dict[str, str] = {}
            for mid in m.move_ids:
                base_pp = int((dex_moves.get(mid) or {}).get("pp") or 10)
                mx = champions_max_pp(base_pp, mid)
                pp_d[mid] = (mx, mx)
                prov_d[mid] = "dex_tracked"
            self.own_move_pp[m.species_id] = pp_d
            self.own_move_pp_provenance[m.species_id] = prov_d
            self.own_disabled_moves[m.species_id] = set()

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
        """Hot-swap our 6-Pokémon roster while preserving Team Preview enemy votes & battle identity."""
        super().set_own_team(
            own_specs,
            team_id=team_id,
            team_label=team_label,
            team_path=team_path,
            t_s=t_s,
            reason=reason,
            auto_detected=auto_detected,
        )
        self.own_slots = [PhysicalSlot(0, "own"), PhysicalSlot(1, "own")]
        self._pending_pivot_species.clear()
        self._last_own_recalled_slot = None
        self._own_fresh_entry.clear()
        self._own_hp_read_turn = {}
        self._own_hp_party_t = {}
        self._own_hp_party_turn = {}
        for k in ("own_slot_0", "own_slot_1", "own_brought", "own_fainted", "own_mega_used"):
            self.manual_overrides.pop(k, None)
        self._last_emitted_sig = None
        self._published_play = None
        self._init_move_pp()
        self._sync_active_lists()
        self.field_tracker.own_screen_turns = self._own_screen_turns()

    # ---- typed field events -------------------------------------------------------------------
    def _apply_field_change(self, ch: FieldChange) -> None:
        """Project one tracker change onto the public fields the policy, damage bridge and HUD read."""
        if ch.kind == "weather":
            self.weather = ch.after
        elif ch.kind == "terrain":
            self.terrain = ch.after
        elif ch.kind == "pseudo_weather":
            self.trick_room = ch.after is not None
        else:
            name = ch.after or ch.before
            target = self.own_side_conditions if ch.side == "own" else self.opp_side_conditions
            if ch.after is None:
                target.discard(str(name))
            else:
                target.add(str(name))
        ev = ch.event
        side = "" if ch.side == "field" else f" ({ch.side} side)"
        count = ""
        eff = self.field_tracker.effects.get(ch.slot)
        if eff is not None and eff.turns_left_at(max(1, self.turn)) is not None:
            count = f" {eff.turns_left_at(max(1, self.turn))}/{eff.total}"
        state = f"{ch.after}{count}" if ch.after else f"{ch.before} ended"
        self._add_event(ev.t_s, "field", f"{state}{side} [{ev.source}]")

    def _apply_field_event(self, ev: FieldEvent | None) -> None:
        if ev is None:
            return
        # An effect that starts during our end-of-turn replacement skips that turn's countdown; a mid-turn
        # pivot replacement (U-turn, Parting Shot) does not.
        after_residual = (
            self._last_decision_phase == "FORCE_SWITCH"
            and self._last_decision_turn == self.turn
            and not self._pending_pivot_species
        )
        ch = self.field_tracker.apply(ev, after_residual=after_residual)
        if ch is not None:
            self._apply_field_change(ch)

    def _ingest_field_log_and_popups(self, obs: FrameObservation, *, new_log: bool) -> None:
        turn = max(0, self.turn)
        # Only a changed log line counts: the same line left on screen into the next turn must not restart a count.
        if new_log:
            self._apply_field_event(normalize_log(obs.log_text, t_s=obs.t_s, turn=turn))
        for pop in obs.popups:
            self._apply_field_event(
                normalize_popup(
                    str(pop.get("text") or ""), is_opponent=bool(pop.get("is_opponent")), t_s=obs.t_s, turn=turn
                )
            )

    def _advance_field_turn(self, t_s: float) -> None:
        if not self.typed_field_events:
            return
        for ch in self.field_tracker.advance_turn(self.turn, t_s):
            self._apply_field_change(ch)

    def update_field_banner(self, t_s: float, banner: dict[str, Any] | None) -> None:
        if not self.typed_field_events:
            super().update_field_banner(t_s, banner)
            return
        if not banner:
            return
        self.last_field_banner = banner
        self._apply_field_event(normalize_banner(banner, t_s=t_s, turn=max(1, self.turn)))

    def _sync_active_lists(self) -> None:
        """Keep legacy ``own_actives`` / ``opp_actives`` lists synchronized with fixed slots."""
        self.own_actives = [s.species_id for s in self.own_slots if s.has_occupant and s.species_id]
        self.opp_actives = [s.species_id for s in self.opp_slots if s.has_occupant and s.species_id]

    def _release_held_turn_decision(self, screen: str) -> DecisionSnapshot | None:
        """Publish a decision held for an HP read once the command menu is left without a battle-log line.

        The move list, a voluntary party peek, or menu frames read as UNKNOWN mean the player is choosing now:
        advice on the HP we have beats none (Dec 6 18:27 replay B2 T5: one menu frame, then move-list frames
        read as UNKNOWN).
        """
        if not (
            self.advice_status == "pending"
            and self.pending_reason == "waiting_for_own_hp_read"
            and any(s.has_occupant for s in self.own_slots)
            and any(s.has_occupant for s in self.opp_slots)
        ):
            return None
        sig = self._compute_decision_sig("TURN_DECISION")
        self.decision_rev += 1
        self._last_emitted_sig = sig
        self._last_decision_phase = "TURN_DECISION"
        self._last_decision_turn = self.turn
        self.choice_reason = "TURN_DECISION"
        self.advice_status = "ready"
        self.pending_reason = None
        self.resolving_menu = None
        return DecisionSnapshot(
            battle_index=self.battle_index,
            turn=self.turn,
            decision_rev=self.decision_rev,
            physical_screen=screen,
            choice_reason="TURN_DECISION",
            advice_status="ready",
            revision_reason="new_turn_decision",
            should_recommend=True,
            recommend_phase="TURN_DECISION",
            acting_slots=self._acting_slot_labels("TURN_DECISION"),
            slot_signature=sig,
        )

    def _own_hp_unread_this_turn(self) -> list[str]:
        """Allies on the field whose HP has not been read on this turn's command menu."""
        out: list[str] = []
        for s in self.own_slots:
            if not (s.has_occupant and s.species_id) or s.species_id in self.own_fainted:
                continue
            if f"own_slot_{s.slot_index}" in self.manual_overrides:
                continue
            if self._own_hp_read_turn.get(s.species_id) == self.turn:
                continue
            if (
                self._own_hp_party_turn.get(s.species_id) == self.turn
                and self._own_hp_party_t.get(s.species_id, -1e9) > self._last_new_log_t_s
            ):
                continue  # read on the forced-switch party screen, no battle-log line since
            out.append(s.species_id)
        return out

    def _alive_own_brought_count(self) -> int:
        brought = list(self.own_brought)
        size = self._brought_size()
        if len(brought) < size:
            # Before all brought mons are known, assume a full bring minus confirmed faints
            return max(0, size - len(self.own_fainted))
        return sum(1 for sp in brought[:size] if sp not in self.own_fainted and self.own_hp.get(sp, (1, 1))[0] > 0)

    def _clear_mon_field_state(self, sp: str, *, is_opp: bool) -> None:
        (self.opp_type_changes if is_opp else self.own_type_changes).pop(sp, None)
        if is_opp:
            self.opp_boosts.pop(sp, None)
            self._release_traps_from_source(sp)
            self.opp_item_evidence.on_opp_left(sp)
            self.opp_perish.pop(sp, None)
            self._opp_history.pop(sp, None)
        else:
            self.own_turns_on_field.pop(sp, None)
            self._own_fresh_entry.discard(sp)
            self.own_choice_locked_move.pop(sp, None)
            self.own_boosts.pop(sp, None)
            self.own_trapped.pop(sp, None)
            self._clear_own_move_locks(sp)
            self.own_protect_streak.pop(sp, None)
            self._own_protect_last_turn.pop(sp, None)
            self._own_turn_acted_protect.discard(sp)
            self.own_disabled_moves[sp] = set()

    def _resolve_own_slot_obs(
        self,
        slot: PhysicalSlot,
        obs: SlotObservation,
        *,
        turn_advanced: bool,
        other_sp: str | None,
    ) -> tuple[str | None, str | None, int | None, bool]:
        """Resolve an own-slot observation without discarding species on garbled HP OCR.

        Returns ``(species_id_or_None, raw_species_id, accepted_hp_or_None, species_confirmed)``.
        """
        sp = obs.species_id
        raw_sp = obs.raw_species_id
        name_hint = obs.name or ""
        hp, mx = obs.hp, obs.max_hp

        # 1) Disambiguate ONLY if max_hp matches a *different* team member's exact Lv50 max_hp.
        #    Garbled OCR like 64/99 or 1/51 matches NO team member and MUST NOT discard species!
        if mx is not None and sp in self.own_by_id:
            exp_mx = self.own_by_id[sp].max_hp
            if mx != exp_mx:
                if name_hint in self.own_by_id and self.own_by_id[name_hint].max_hp == mx:
                    sp = name_hint
                    if not raw_sp.startswith(sp):
                        raw_sp = sp
                else:
                    mx_matches = [m.species_id for m in self.own_specs if m.max_hp == mx]
                    if len(mx_matches) == 1 and obs.species_confidence < 0.85:
                        sp = mx_matches[0]
                        if not raw_sp.startswith(sp):
                            raw_sp = sp
                    # Otherwise mx is a garbled OCR digit (e.g. 99 or 51) -> drop HP only!

        if sp not in self.own_by_id:
            if name_hint in self.own_by_id:
                sp = name_hint
                raw_sp = name_hint
            else:
                return None, None, None, False

        # Reject species already confirmed fainted with 0 HP unless a brand-new battle started
        if sp in self.own_fainted and self.own_hp.get(sp, (0, 1))[0] <= 0:
            return None, None, None, False

        exp_mx = self.own_by_id[sp].max_hp
        hp_valid_fraction = hp is not None and mx is not None and mx == exp_mx and 0 <= hp <= exp_mx

        # Positive species confirmation: exact HP match OR strong CNN (>=0.70) OR exact closed-set nameplate OR same slot occupant
        species_confirmed = bool(
            hp_valid_fraction
            or (obs.species_confidence >= 0.70)
            or (name_hint == sp)
            or (slot.species_id == sp)
        )
        if not species_confirmed:
            return None, None, None, False

        # Prevent impossible Species Clause duplicate across both own physical slots
        if other_sp is not None and sp == other_sp:
            return None, None, None, False

        # Validate HP against HP bar AND same-turn noisy OCR spikes (e.g. 151 -> 15 -> 151)
        accepted_hp: int | None = None
        if hp_valid_fraction and hp is not None:
            bar_ok = True
            if obs.hp_bar_percent is not None:
                ocr_pct = 100.0 * hp / exp_mx
                if abs(ocr_pct - obs.hp_bar_percent) > 35.0:
                    bar_ok = False
            if bar_ok:
                prev_cur = self.own_hp.get(sp, (exp_mx, exp_mx))[0]
                # A spike only counts against a value already read on this turn's menu; the first good
                # read of a turn replaces last turn's HP at once (Dec 7 21:00 B1 T8: 207 -> 72 after a
                # misread first frame took two more frames to accept).
                same_turn_huge_jump = (
                    not turn_advanced
                    and not self._has_received_anim_since_decision
                    and slot.species_id == sp
                    and prev_cur > 0
                    and self._own_hp_read_turn.get(sp) == self.turn
                    and abs(hp - prev_cur) > max(30, int(0.25 * exp_mx))
                )
                if same_turn_huge_jump:
                    # Require 2 consecutive matching frames before accepting a sudden same-turn HP jump
                    if slot.pending_hp_jump is not None and abs(slot.pending_hp_jump[0] - hp) <= 2:
                        accepted_hp = hp
                        slot.pending_hp_jump = None
                    else:
                        slot.pending_hp_jump = (hp, obs.hp_percent or 0.0)
                else:
                    accepted_hp = hp
                    slot.pending_hp_jump = None

        return sp, raw_sp, accepted_hp, True

    def _update_own_slots_from_obs(self, obs: FrameObservation, *, turn_advanced: bool) -> bool:
        """Update fixed ``own_slots[0..1]``; returns True if at least one ally card resolved."""
        resolved: list[tuple[str | None, str | None, int | None, bool]] = []
        chosen_a: str | None = None
        for idx in (0, 1):
            s_obs = obs.own_slots[idx]
            if s_obs is None:
                resolved.append((None, None, None, False))
                continue
            r = self._resolve_own_slot_obs(
                self.own_slots[idx],
                s_obs,
                turn_advanced=turn_advanced,
                other_sp=chosen_a if idx == 1 else None,
            )
            if idx == 0 and r[3]:
                chosen_a = r[0]
            resolved.append(r)

        any_resolved = any(r[3] for r in resolved)
        if obs.physical_screen == "TURN_DECISION" and not any_resolved:
            # Zero ally cards resolved on a stray transition frame -> hold all state steady!
            return False

        alive_brought = self._alive_own_brought_count()
        for idx in (0, 1):
            slot = self.own_slots[idx]
            s_obs = obs.own_slots[idx]
            sp, raw_sp, accepted_hp, ok = resolved[idx]
            if ok and sp is not None:
                prev_sp = slot.species_id
                if prev_sp and prev_sp != sp:
                    # Positive switch/replacement out of this physical slot
                    self._clear_mon_field_state(prev_sp, is_opp=False)
                slot.status = "OCCUPIED"
                slot.species_id = sp
                slot.raw_species_id = raw_sp or sp
                slot.last_seen_t_s = obs.t_s
                slot.vacant_reason = None
                self._ensure_brought(sp)

                if (
                    raw_sp
                    and is_mega_form_of(raw_sp, sp, self.dex)
                    and not self.own_mega_used
                ):
                    self.own_mega_used = True
                    self.own_mega_species = raw_sp
                    self._add_event(obs.t_s, "mega", f"Detected own Mega Evolution: {raw_sp}")

                if accepted_hp is not None:
                    exp_mx = self.own_by_id[sp].max_hp
                    self.own_hp[sp] = (accepted_hp, exp_mx)
                    if obs.physical_screen == "TURN_DECISION":
                        self._own_hp_read_turn[sp] = self.turn
                    if accepted_hp == 0:
                        self.own_fainted.add(sp)
                        self._clear_mon_field_state(sp, is_opp=False)

                if sp in self._own_fresh_entry:
                    self._own_fresh_entry.discard(sp)
                    self.own_turns_on_field[sp] = 0
                elif sp not in self.own_turns_on_field:
                    self.own_turns_on_field[sp] = 0
                elif turn_advanced and prev_sp == sp:
                    self.own_turns_on_field[sp] += 1
            else:
                # Missing/unreadable crop on this slot!
                card_present = bool(s_obs.card_present) if s_obs is not None else False
                other_slot = self.own_slots[1 - idx]
                other_ok = resolved[1 - idx][3] or other_slot.has_occupant
                # Confirm TRUE VACANCY with positive evidence: <= 1 alive brought mon and the sole
                # survivor occupies the other slot (sticky once CONFIRMED_VACANT so arena floor dots
                # flickering card_present=True never demote CONFIRMED_VACANT back to UNINITIALIZED!).
                if alive_brought <= 1 and other_ok and (not card_present or slot.status == "CONFIRMED_VACANT"):
                    if slot.species_id and slot.species_id in self.own_fainted:
                        self._clear_mon_field_state(slot.species_id, is_opp=False)
                    slot.status = "CONFIRMED_VACANT"
                    slot.species_id = None
                    slot.raw_species_id = None
                    slot.vacant_reason = "bring4_exhausted_no_card"
                elif slot.species_id and slot.species_id not in self.own_fainted:
                    # Transient dropout of a living occupant -> OCCLUDED, NEVER collapse or clear!
                    slot.status = "OCCLUDED"
                    if slot.species_id in self._own_fresh_entry:
                        self._own_fresh_entry.discard(slot.species_id)
                        self.own_turns_on_field[slot.species_id] = 0
                    elif turn_advanced and slot.species_id in self.own_turns_on_field:
                        self.own_turns_on_field[slot.species_id] += 1
                else:
                    # Prior occupant fainted (or slot uninitialized) and replacement not read yet
                    slot.status = "UNINITIALIZED"
                    slot.species_id = None
                    slot.raw_species_id = None

        self._sync_active_lists()
        return True

    def _update_opp_slots_from_obs(self, obs: FrameObservation, *, turn_advanced: bool = False) -> None:
        """Update fixed ``opp_slots[0..1]`` with bring-4 invariants and Commander/vacancy tracking."""
        # Resolve any nicknamed opponent faint (e.g. "The opposing Sally fainted!") once one of the
        # previously active opponent occupants disappears or is replaced on the next TURN_DECISION.
        if self._pending_unmatched_opp_faint_candidates:
            seen_now = {
                self._canon_cosmetic_species(s_obs.species_id)
                for s_obs in obs.opp_slots
                if s_obs is not None and s_obs.species_id and s_obs.species_id != "unknown"
            }
            departed = [sp for sp in self._pending_unmatched_opp_faint_candidates if sp not in seen_now]
            if len(departed) == 1:
                sp_gone = departed[0]
                self.opp_fainted.add(sp_gone)
                self.opp_hp[sp_gone] = 0
                self._clear_mon_field_state(sp_gone, is_opp=True)
                self._add_event(obs.t_s, "faint", f"Opponent {sp_gone} confirmed fainted (nickname match)")
                self._pending_unmatched_opp_faint_candidates.clear()
            elif len(departed) >= 2 and not seen_now:
                # Don't resolve on blank transition frame
                pass

        manual_opp_fainted = set(self.manual_overrides.get("opp_fainted") or ())
        candidates: list[tuple[int, int, float, str, str, SlotObservation]] = []

        for idx in (0, 1):
            s_obs = obs.opp_slots[idx]
            if s_obs is None:
                continue
            sp = self._canon_cosmetic_species(s_obs.species_id)
            raw_sp = s_obs.raw_species_id
            if sp == "unknown":
                continue
            has_name = bool(s_obs.name)
            has_pct_ocr = s_obs.hp_source == "enemy_percent_ocr"
            if sp in self.opp_fainted:
                # Self-heal a false party-screen/OCR faint if the opponent is unambiguously alive
                # right now on the battle HUD (live % OCR >= 1% + nameplate or >= 0.85 CNN), unless
                # explicitly pinned fainted via Manual Override.
                live_proof = (
                    sp not in manual_opp_fainted
                    and has_pct_ocr
                    and (s_obs.hp_percent is not None and float(s_obs.hp_percent) >= 1.0)
                    and (has_name or (s_obs.species_confidence_kind == "cnn_probability" and s_obs.species_confidence >= 0.85))
                )
                if live_proof:
                    self.opp_fainted.discard(sp)
                    self._add_event(obs.t_s, "un_faint", f"Opponent {sp} visibly alive on HUD ({int(round(float(s_obs.hp_percent)))}%) — cleared false faint")
                else:
                    continue
            if (
                s_obs.hp_source == "enemy_bar_geometry"
                and not has_name
                and s_obs.species_confidence_kind == "phash_1_minus_distance"
                and s_obs.species_confidence < 0.45
            ):
                continue
            if len(self.opp_confirmed_brought) >= 4 and sp not in self.opp_confirmed_brought:
                continue
            strong = (
                has_pct_ocr
                or has_name
                or (s_obs.species_confidence_kind == "cnn_probability" and s_obs.species_confidence >= 0.70)
                or (s_obs.hp_source == "unavailable" and s_obs.species_confidence_kind == "unavailable")
            )
            q_rank = (1 if strong else 0) + (1 if sp in self.opp_confirmed_brought else 0)
            candidates.append((idx, q_rank, s_obs.species_confidence, sp, raw_sp, s_obs))

        max_opp_alive = max(0, 4 - len(self.opp_fainted))

        if len(candidates) > max_opp_alive:
            kept = sorted(candidates, key=lambda x: (-x[1], -x[2], x[0]))[:max_opp_alive]
            candidates = sorted(kept, key=lambda x: x[0])

        prev_opp_active_set = {s.species_id for s in self.opp_slots if s.species_id}
        prev_confirmed_set = set(self.opp_confirmed_brought)
        by_idx = {c[0]: c for c in candidates}
        # Deduplicate same species across opp_a & opp_b
        if 0 in by_idx and 1 in by_idx and by_idx[0][3] == by_idx[1][3]:
            if by_idx[0][1] >= by_idx[1][1]:
                del by_idx[1]
            else:
                del by_idx[0]

        # Upgrade any base-species nickname bindings (e.g. "deedee" -> "indeedee")
        # once the exact active forme (e.g. "indeedeef") appears on the field.
        if self.opp_nickname_map and by_idx:
            for i in (0, 1):
                if i not in by_idx:
                    continue
                sp_now = by_idx[i][3]
                base_now = self._base_species_token(sp_now)
                if sp_now != base_now:
                    for nk, mapped_v in list(self.opp_nickname_map.items()):
                        if mapped_v == base_now:
                            self.opp_nickname_map[nk] = sp_now

        # Learn nicknames from the HP plates: each plate shows the nickname next to the species icon
        # (Dec 7 21:00 B3: "Mothra" over Volcarona, "Borat" over Raichu, sent out together as leads).
        plate_bound: set[str] = set()
        for i in (0, 1):
            if i in by_idx and by_idx[i][1] >= 1:
                s_cur = by_idx[i][5]
                if s_cur.name_text and s_cur.species_confidence >= 0.85:
                    if self._learn_opp_plate_nickname(obs.t_s, s_cur.name_text, by_idx[i][3]):
                        plate_bound.add(by_idx[i][3])

        # Auto-learn opponent nicknames from send-out logs ("sent out dumb_cat and Gholdengo!")
        if self._pending_opp_sendout_nicks and by_idx:
            # The first name sent out takes the right-hand plate (opp slot B): "sent out Mothra and Borat"
            # put Mothra in slot B and Borat in slot A (same order in all 3 battles of Dec 7 21:00).
            now_species = [by_idx[i][3] for i in (1, 0) if i in by_idx and by_idx[i][3] not in plate_bound]
            mapped_species = set(self.opp_nickname_map.values())
            unmatched_new = [sp for sp in now_species if sp not in prev_opp_active_set and sp not in prev_confirmed_set]
            if not unmatched_new:
                unmatched_new = [sp for sp in now_species if sp not in prev_opp_active_set and sp not in mapped_species]
            if not unmatched_new:
                unmatched_new = [sp for sp in now_species if sp not in mapped_species]
            if len(self._pending_opp_sendout_nicks) == 1 and len(unmatched_new) == 1:
                self._bind_opp_nickname(obs.t_s, self._pending_opp_sendout_nicks[0], unmatched_new[0])
                self._pending_opp_sendout_nicks.clear()
            elif len(self._pending_opp_sendout_nicks) == len(unmatched_new) and len(unmatched_new) > 0:
                for nk, sp_u in zip(self._pending_opp_sendout_nicks, unmatched_new):
                    self._bind_opp_nickname(obs.t_s, nk, sp_u)
                self._pending_opp_sendout_nicks.clear()
            elif unmatched_new:
                # Clear stale send-out buffer if extra unmatched species arrived
                self._pending_opp_sendout_nicks.clear()

        for idx in (0, 1):
            slot = self.opp_slots[idx]
            s_obs = obs.opp_slots[idx]
            if idx in by_idx:
                _i, q_rank, _conf, sp, raw_sp, s_cur = by_idx[idx]
                prev_sp = slot.species_id
                if prev_sp and prev_sp != sp:
                    self._clear_mon_field_state(prev_sp, is_opp=True)
                slot.status = "OCCUPIED"
                slot.species_id = sp
                slot.raw_species_id = raw_sp
                slot.last_seen_t_s = obs.t_s
                slot.vacant_reason = None
                if q_rank >= 1:
                    self._record_opp_confirmed(sp)
                elif sp not in self.opp_seen_in_battle:
                    self.opp_seen_in_battle.append(sp)
                if sp not in self.enemy_team and len(self.enemy_team) < 6:
                    self.enemy_team.append(sp)
                if is_mega_form_of(raw_sp, sp, self.dex):
                    self.opp_mega_species = raw_sp
                if s_cur.hp_percent is not None:
                    p_int = max(0, min(100, int(round(s_cur.hp_percent))))
                    is_exact = s_cur.hp_source != "enemy_bar_geometry"
                    same_turn_same_mon = (
                        not turn_advanced
                        and not self._has_received_anim_since_decision
                        and prev_sp == sp
                        and sp in self.opp_hp
                    )
                    if same_turn_same_mon:
                        # Suppress same-turn bar-edge jitter (e.g. Heatran 93% <-> 100%)
                        # and single-frame HP OCR spikes/dips (e.g. 68% -> 100%, 100% -> 2%)
                        prev_p = self.opp_hp[sp]
                        prev_exact = self.opp_hp_exact.get(sp, True)
                        if (prev_exact and not is_exact) or abs(p_int - prev_p) <= 8 or (prev_p > 5 and abs(p_int - prev_p) > 15):
                            if abs(p_int - prev_p) <= 8:
                                self._opp_hp_pending.pop(sp, None)
                        else:
                            # HP cannot change inside one decision window (no animation since the menu
                            # opened): a 9-15 point change is a misread unless it repeats on
                            # OPP_HP_CONFIRM_FRAMES consecutive frames (Dec 6 20:05 T7/T8 Mega Salamence
                            # 91% <-> 100% flips re-issued the same advice 7 times).
                            pend = self._opp_hp_pending.get(sp)
                            count = pend[1] + 1 if pend is not None and abs(pend[0] - p_int) <= 2 else 1
                            if count >= OPP_HP_CONFIRM_FRAMES:
                                self.opp_hp[sp] = p_int
                                self.opp_hp_exact[sp] = is_exact
                                self._opp_hp_pending.pop(sp, None)
                            else:
                                self._opp_hp_pending[sp] = (p_int, count)
                    else:
                        self.opp_hp[sp] = p_int
                        self.opp_hp_exact[sp] = is_exact
                        self._opp_hp_pending.pop(sp, None)
                    if self.opp_hp.get(sp, 100) == 0:
                        self.opp_fainted.add(sp)
                        self._clear_mon_field_state(sp, is_opp=True)
            else:
                card_present = bool(s_obs.card_present) if s_obs is not None else False
                other_occupied = (1 - idx) in by_idx or self.opp_slots[1 - idx].status == "OCCUPIED"
                other_sp = (
                    by_idx[1 - idx][3]
                    if (1 - idx) in by_idx
                    else (self.opp_slots[1 - idx].species_id if self.opp_slots[1 - idx].status == "OCCUPIED" else None)
                )
                # Preserve HIDDEN_COMMANDER (Tatsugiri inside Dondozo) unless Dondozo left/fainted
                if slot.status == "HIDDEN_COMMANDER":
                    partner = self.opp_slots[1 - idx]
                    if partner.species_id == "dondozo" and "dondozo" not in self.opp_fainted:
                        continue
                    slot.status = "OCCLUDED"

                # VGC Species Clause: never retain an OCCLUDED duplicate of the species now OCCUPIED in the other slot!
                is_duplicate_of_other = bool(slot.species_id and other_sp and slot.species_id == other_sp)

                if not card_present and (
                    (max_opp_alive <= 1 and other_occupied)
                    or (slot.species_id in self.opp_fainted and max_opp_alive <= (1 if other_occupied else 0))
                ):
                    if slot.species_id and not is_duplicate_of_other:
                        self._clear_mon_field_state(slot.species_id, is_opp=True)
                    slot.status = "CONFIRMED_VACANT"
                    slot.species_id = None
                    slot.raw_species_id = None
                    slot.vacant_reason = "opp_bring4_exhausted"
                elif slot.species_id and slot.species_id not in self.opp_fainted and not is_duplicate_of_other:
                    slot.status = "OCCLUDED"
                else:
                    slot.status = "UNINITIALIZED"
                    slot.species_id = None
                    slot.raw_species_id = None

        self._sync_active_lists()

    def _learn_opp_plate_nickname(self, t_s: float, plate_text: str, sp: str) -> bool:
        """Bind the name on an opponent HP plate to the species recognised under it; True when bound now."""
        tok = to_id(plate_text)
        if len(tok) < 3 or sum(c.isalpha() for c in tok) < 3:
            return False
        base = self._base_species_token(sp)
        if tok in (sp, base) or self._strip_ocr_bang(tok) in (sp, base):
            return False  # the plate shows the species name
        if self._resolve_opp_nickname(tok) == sp:
            return False  # already known
        # An OCR variant of a species name is not a nickname; one that looks like another species is too risky.
        pool = list(dict.fromkeys(self.opp_actives + [s for s in self.enemy_team if s != "unknown"] + [sp]))
        for cand in pool:
            sc = max(
                difflib.SequenceMatcher(None, tok, cand).ratio(),
                difflib.SequenceMatcher(None, tok, self._base_species_token(cand)).ratio(),
            )
            if sc >= 0.75:
                return False
        key = (tok, sp)
        self._opp_plate_votes[key] = self._opp_plate_votes.get(key, 0) + 1
        pending_hit = next((p for p in self._pending_opp_sendout_nicks if self._nick_tokens_match(tok, p)), None)
        if pending_hit is None and self._opp_plate_votes[key] < OPP_PLATE_NICK_VOTES:
            return False
        # The plate outranks an earlier send-out guess that tied this name to another species.
        for nick in [n for n, mapped in self.opp_nickname_map.items() if mapped != sp and self._nick_tokens_match(tok, n)]:
            self.opp_nickname_map.pop(nick, None)
        self._bind_opp_nickname(t_s, tok, sp)
        if pending_hit is not None:
            if self._resolve_opp_nickname(pending_hit) != sp:
                self._bind_opp_nickname(t_s, pending_hit, sp)
            self._pending_opp_sendout_nicks = [
                p for p in self._pending_opp_sendout_nicks if not self._nick_tokens_match(tok, p)
            ]
        return True

    def _is_turn_evidence_log(self, text: str) -> bool:
        """A new log line that reads like a battle message (not OCR of a menu panel such as "Ui Cvciy")."""
        words = re.findall(r"[a-z]{3,}", (text or "").lower())
        if not words or any(w in _MENU_PANEL_WORDS for w in words):
            return False
        names = {
            tok
            for sp in list(self.own_by_id) + [s for s in self.enemy_team if s != "unknown"] + list(self.opp_nickname_map)
            for tok in (sp, self._base_species_token(sp))
            if len(tok) >= 4
        }
        move_words = {
            w
            for mv in [mv for m in self.own_specs for mv in m.moves]
            + [mv for mvs in self.opp_revealed_moves.values() for mv in mvs]
            for w in re.findall(r"[a-z]{4,}", mv.lower())
        } - _MENU_BUTTON_WORDS
        for w in words:
            w2 = w[:-1] if len(w) >= 5 and w[-1] in ("l", "i") else w
            if w in _BATTLE_LOG_WORDS or w2 in _BATTLE_LOG_WORDS or w2 in move_words:
                return True
            if any(k in w for k in ("used", "sent", "faint", "protect", "effective", "defeat")):
                return True
            if len(w) >= 4 and any(n in w or difflib.SequenceMatcher(None, w2, n).ratio() >= 0.8 for n in names):
                return True
        return False

    def _process_log_and_popups_state_machine(self, obs: FrameObservation) -> None:
        prev_log = self._last_norm_log
        prev_opp_fainted = set(self.opp_fainted)
        if self.typed_field_events:
            # The inherited string branches also write weather/terrain/screens; the typed tracker owns them here.
            saved_field = (
                self.weather,
                self.terrain,
                self.trick_room,
                set(self.own_side_conditions),
                set(self.opp_side_conditions),
            )
            self.update_log_and_popups(obs.t_s, obs.log_text, obs.popups)
            (
                self.weather,
                self.terrain,
                self.trick_room,
                self.own_side_conditions,
                self.opp_side_conditions,
            ) = saved_field
            self._ingest_field_log_and_popups(obs, new_log=self._last_norm_log != prev_log)
        else:
            self.update_log_and_popups(obs.t_s, obs.log_text, obs.popups)

        # Detect newly observed own-move usage -> decrement tracked PP + detect pivot moves!
        if obs.log_text and self._last_norm_log != prev_log:
            low = obs.log_text.lower().strip()
            m_use = re.search(r"([a-z0-9'\- ]+?)\s+used\s+([a-z0-9'\- ]+?)[!\.]?$", low)
            if m_use:
                actor_txt = m_use.group(1).strip()
                raw_mv = m_use.group(2).strip()
                if not actor_txt.startswith("the opposing") and not actor_txt.startswith("opposing"):
                    actor_id = to_id(actor_txt)
                    matched_sp = next(
                        (sp for sp in self.own_actives if self._species_in_text(sp, actor_id)),
                        None,
                    )
                    if matched_sp is not None and matched_sp in self.own_by_id:
                        mv_id = self._match_move_id(raw_mv, self.own_by_id[matched_sp].move_ids)
                        if mv_id and matched_sp in self.own_move_pp and mv_id in self.own_move_pp[matched_sp]:
                            cur_pp, max_pp = self.own_move_pp[matched_sp][mv_id]
                            self.own_move_pp[matched_sp][mv_id] = (max(0, cur_pp - 1), max_pp)
                        if mv_id in _PIVOT_MOVES:
                            self._pending_pivot_species.add(matched_sp)

            # Track own mid-turn recall / pivot ("Froslass, come back!" / "Incineroar went back to CalmMindVGC!")
            if ("come back" in low or "switch out" in low or "went back to" in low) and "opposing" not in low:
                for slot in self.own_slots:
                    if slot.species_id and self._species_in_text(slot.species_id, to_id(low)):
                        self._clear_mon_field_state(slot.species_id, is_opp=False)
                        self._last_own_recalled_slot = slot.slot_index
                        if "went back to" in low:
                            self._pending_pivot_species.add(slot.species_id)
                        break
            m_go = re.search(r"\bgo[l!,\s]+([a-z0-9'\- ,]+?)[!l\.]?$", low)
            if m_go and "opposing" not in low:
                for go_chunk in re.split(r"\band\b|,", m_go.group(1), flags=re.IGNORECASE):
                    go_id = to_id(go_chunk)
                    if not go_id:
                        continue
                    sp_in = next(
                        (m.species_id for m in self.own_specs if self._species_in_text(m.species_id, go_id)),
                        None,
                    )
                    if sp_in and sp_in not in self.own_fainted and not any(s.species_id == sp_in for s in self.own_slots):
                        self._ensure_brought(sp_in)
                        target_idx = self._last_own_recalled_slot
                        if target_idx is None:
                            target_idx = next(
                                (s.slot_index for s in self.own_slots if s.species_id is None or s.species_id in self.own_fainted),
                                None,
                            )
                        if target_idx is not None:
                            sl = self.own_slots[target_idx]
                            if sl.species_id and sl.species_id != sp_in:
                                self._clear_mon_field_state(sl.species_id, is_opp=False)
                            sl.status = "OCCUPIED"
                            sl.species_id = sp_in
                            sl.raw_species_id = sp_in
                            sl.last_seen_t_s = obs.t_s
                            self.own_turns_on_field[sp_in] = 0
                            self._own_fresh_entry.add(sp_in)
                            self._last_own_recalled_slot = None

            # Track nicknamed opponent faints (e.g. "The opposing Sally fainted!" or EasyOCR "tainted")
            if ("the opposing" in low or low.startswith("opposing ")) and re.search(r"\b[ft]ainted", low):
                if self.opp_fainted == prev_opp_fainted:
                    cands = {s.species_id for s in self.opp_slots if s.has_occupant and s.species_id}
                    if cands:
                        self._pending_unmatched_opp_faint_candidates.update(cands)

            # Detect Tatsugiri Commander (occupied-but-hidden slot!)
            if "commander" in low or "dondozo's mouth" in low or "dondozo s mouth" in low:
                for slot in self.opp_slots:
                    if slot.species_id and slot.species_id.startswith("tatsugiri"):
                        slot.status = "HIDDEN_COMMANDER"
                        self._add_event(obs.t_s, "commander", f"Opponent {slot.species_id} hidden (Commander)")

            # Reflect newly confirmed faints onto fixed slots immediately
            for slot in self.own_slots:
                if slot.species_id and slot.species_id in self.own_fainted:
                    self._clear_mon_field_state(slot.species_id, is_opp=False)
            for slot in self.opp_slots:
                if slot.species_id and slot.species_id in self.opp_fainted:
                    self._clear_mon_field_state(slot.species_id, is_opp=True)

        for pop in obs.popups:
            ptxt = str(pop.get("text") or "").lower()
            if "commander" in ptxt and pop.get("is_opponent"):
                for slot in self.opp_slots:
                    if slot.species_id and slot.species_id.startswith("tatsugiri"):
                        slot.status = "HIDDEN_COMMANDER"

        self._sync_active_lists()

    def _reconcile_singles_pivot(self, obs: FrameObservation) -> bool:
        """A KO by U-turn can replace the opponent before our next command menu."""
        slot = self.opp_slots[1]
        old = slot.species_id
        moved = self._opp_turn_field_moves()
        if not old or old not in moved["out"] or "opp_slot_1" in self.manual_overrides:
            return True
        # Bench HP is visible too. Require both log events and a live row for the arrival.
        if len(moved["in"]) != 1:
            return False
        new = next(iter(moved["in"]))
        if new == old or new in self.opp_fainted or new not in self.enemy_team:
            return False
        if not obs.party_opp_hp_percents.get(self.enemy_team.index(new)):
            return False
        self._clear_mon_field_state(old, is_opp=True)
        self.opp_slots[1] = PhysicalSlot(1, "opp", "OCCUPIED", new, new, obs.t_s)
        return True

    def _compute_decision_sig(self, phase: str) -> tuple[Any, ...]:
        own_sig = tuple(
            (s.slot_index, s.status, s.species_id, self.own_hp.get(s.species_id, (0, 0))[0] if s.species_id else None)
            for s in self.own_slots
        )
        opp_sig = tuple(
            (
                s.slot_index,
                s.status,
                s.species_id,
                (
                    int(round(self.opp_hp.get(s.species_id, 100) / 5.0) * 5)
                    if self.opp_hp_exact.get(s.species_id, True)
                    else int(round(self.opp_hp.get(s.species_id, 100) / 10.0) * 10)
                )
                if s.species_id
                else None,
            )
            for s in self.opp_slots
        )
        if phase == "TEAM_PREVIEW":
            return ("TEAM_PREVIEW", self.battle_index, self.active_team_id, tuple(self.enemy_team))
        if phase == "FORCE_SWITCH":
            return (
                "FORCE_SWITCH",
                self.battle_index,
                self.active_team_id,
                self.turn,
                tuple(sorted(self.own_fainted)),
                tuple(sorted(self._pending_pivot_species)),
                own_sig,
                opp_sig,
            )
        return (
            "TURN_DECISION",
            self.battle_index,
            self.active_team_id,
            self.turn,
            own_sig,
            opp_sig,
            tuple(self.own_brought),
            tuple(sorted(self.own_fainted)),
            tuple(sorted(self.opp_fainted)),
            tuple(sorted(self.own_choice_locked_move.items())),
            tuple(sorted(self.own_type_changes.items())),
            tuple(sorted(self.opp_type_changes.items())),
            tuple((s.species_id, tuple(sorted(self.own_boosts.get(s.species_id, {}).items()))) for s in self.own_slots if s.species_id),
            tuple((s.species_id, tuple(sorted(self.opp_boosts.get(s.species_id, {}).items()))) for s in self.opp_slots if s.species_id),
            tuple((s.species_id, self.own_status.get(s.species_id)) for s in self.own_slots if s.species_id),
            tuple((s.species_id, self.opp_status.get(s.species_id)) for s in self.opp_slots if s.species_id),
            tuple((s.species_id, s.species_id in self.own_trapped) for s in self.own_slots if s.species_id),
            tuple((s.species_id, self.own_protect_streak.get(s.species_id, 0)) for s in self.own_slots if s.species_id),
            self.own_mega_used,
            self.weather,
            self.terrain,
            tuple(sorted(self.own_side_conditions)),
            tuple(sorted(self.opp_side_conditions)),
            self.trick_room,
        )

    def _acting_slot_labels(self, phase: str) -> tuple[str, ...]:
        if phase == "TEAM_PREVIEW":
            return ("preview",)
        if phase == "FORCE_SWITCH":
            labels = []
            for s in self.own_slots:
                if s.species_id and (
                    s.species_id in self.own_fainted
                    or self.own_hp.get(s.species_id, (1, 1))[0] <= 0
                    or s.species_id in self._pending_pivot_species
                ):
                    labels.append("p1a" if s.slot_index == 0 else "p1b")
            return tuple(labels) or ("p1a",)
        labels = []
        for s in self.own_slots:
            if s.has_occupant:
                labels.append("p1a" if s.slot_index == 0 else "p1b")
        return tuple(labels)

    def classify_publication(self, snap: DecisionSnapshot, rec: dict[str, Any]) -> DecisionSnapshot:
        """Keep the latest scores and board, but publish a command only when the play changes."""
        actors = tuple(s.species_id for s in self.own_slots)
        vacancy = (frozenset(self.own_fainted), frozenset(self._pending_pivot_species))
        key = (self.battle_index, self.turn, self.active_team_id, snap.recommend_phase, snap.acting_slots,
               actors, vacancy, rec.get("top_command"), rec.get("top_human"))
        if (snap.recommend_phase in ("TURN_DECISION", "FORCE_SWITCH") and rec.get("top_command")
                and self._published_play == key and snap.revision_reason != "manual_override"):
            rec["evidence_refresh"] = True
            return replace(snap, revision_reason="evidence_refresh")
        self._published_play = key
        return snap

    def ingest(self, obs: FrameObservation) -> DecisionSnapshot:
        """Consume one timestamped ``FrameObservation`` and return the authoritative ``DecisionSnapshot``."""
        if self._singles():
            own_s = tuple(obs.own_slots) + (None, None)
            opp_s = tuple(obs.opp_slots) + (None, None)
            obs = replace(obs, own_slots=(own_s[0], None), opp_slots=(None, opp_s[1]))
            self._enforce_format_slots()
        screen = obs.physical_screen
        if (
            screen == "PARTY_SCREEN"
            and self.turn == 0
            and not self.in_battle
            and not self.battle_over
            and self.tp_votes
        ):
            # No party screen exists between team preview and the first command
            # menu. This is a preview frame whose prompt OCR failed (the bring-4
            # "Done" screen); counting it as in-battle made the next preview
            # frame start a new battle (Dec 8 23:25 b01->b02, b04->b05).
            screen = "TEAM_PREVIEW"
        self.physical_screen = screen

        if (screen == "COMMUNICATING" or obs.communicating) and self.in_battle:
            # A confirmed order cannot be restored by a following menu fade.
            self._published_play = None
            self._has_received_anim_since_decision = True
            self._saw_battle_log_since_decision = True
            self.advice_status = "expired"
            self.choice_reason = "NONE"
            self.pending_reason = self.resolving_menu = None
            self.prev_state = "ANIMATION"
            return DecisionSnapshot(self.battle_index, self.turn, self.decision_rev, screen, "NONE",
                                    "expired", clear_advice=True, revision_reason="order_confirmed")

        # 1) TEAM_PREVIEW
        if screen == "TEAM_PREVIEW":
            was_battle = self.in_battle or self.battle_over
            if obs.tp_enemy_slots:
                self.update_teampreview(obs.t_s, obs.tp_enemy_slots)
            elif was_battle:
                self.reset_battle()
            if obs.tp_ally_slots:
                self.update_teampreview_ally(obs.t_s, obs.tp_ally_slots)
            if obs.tp_own_selected:
                self.update_teampreview_own_selections(obs.t_s, obs.tp_own_selected)
            self._enforce_manual_overrides()
            self._last_decision_t_s = obs.t_s
            self.choice_reason = "TEAM_PREVIEW"
            self.prev_state = "TEAM_PREVIEW"
            valid_enemies = [s for s in self.enemy_team if s != "unknown"]
            if len(valid_enemies) >= 4 and (len(self.tp_votes) >= 2 or "enemy_team" in self.manual_overrides):
                sig = self._compute_decision_sig("TEAM_PREVIEW")
                changed = sig != self._last_emitted_sig
                if changed:
                    self.decision_rev += 1
                    self._last_emitted_sig = sig
                    self._last_decision_phase = "TEAM_PREVIEW"
                    self._last_decision_turn = 0
                self.advice_status = "ready"
                self.pending_reason = None
                self.resolving_menu = None
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=0,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason="TEAM_PREVIEW",
                    advice_status="ready",
                    should_recommend=changed,
                    clear_advice=was_battle and not changed,
                    recommend_phase="TEAM_PREVIEW",
                    acting_slots=("preview",),
                    slot_signature=sig,
                )
            self.advice_status = "pending"
            self.pending_reason = "waiting_for_opponent_roster"
            self.resolving_menu = "TEAM_PREVIEW"
            return DecisionSnapshot(
                battle_index=self.battle_index,
                turn=0,
                decision_rev=self.decision_rev,
                physical_screen=screen,
                choice_reason="TEAM_PREVIEW",
                advice_status="pending",
                pending_reason=self.pending_reason,
                resolving_menu=self.resolving_menu,
                clear_advice=was_battle,
            )

        # 2) RESULTS
        if screen == "RESULTS":
            if self.in_battle:
                self.battle_over = True
                if self.prev_state != "RESULTS":
                    self._add_event(obs.t_s, "results", f"Battle #{self.battle_index} finished.")
            self.choice_reason = "NONE"
            self.advice_status = "expired" if self.in_battle else "idle"
            self.pending_reason = None
            self.resolving_menu = None
            self.prev_state = "RESULTS"
            return DecisionSnapshot(
                battle_index=self.battle_index,
                turn=self.turn,
                decision_rev=self.decision_rev,
                physical_screen=screen,
                choice_reason="NONE",
                advice_status=self.advice_status,
                clear_advice=True,
            )

        # 3) TURN_DECISION (Command menu)
        if screen == "TURN_DECISION" and not self.battle_over:
            self.in_battle = True
            self._pending_pivot_species.clear()
            self._anim_streak_count = 0
            turn_advanced = False
            if self.turn == 0:
                self.turn = 1
                turn_advanced = True
                self._turn_entered_t_s = obs.t_s
            elif (
                self.prev_state in ("ANIMATION", "UNKNOWN", "TEAM_PREVIEW", "BATTLE_INTRO", "LOADING", "FORCE_SWITCH")
                and (obs.t_s - self._last_decision_t_s) >= 2.5
                # Positive evidence that the turn resolved: a battle-log line, a forced replacement, or a
                # gap no menu wobble produces (Dec 6 20:05: move-list frames misread as ANIMATION for
                # 2-3 s advanced the turn with no log and re-issued the same advice).
                and (
                    self._saw_battle_log_since_decision
                    or self.prev_state in ("FORCE_SWITCH", "TEAM_PREVIEW", "BATTLE_INTRO")
                    or (obs.t_s - self._last_decision_t_s) >= TURN_ADVANCE_NO_LOG_GAP_S
                )
            ):
                self.turn += 1
                turn_advanced = True
                self._turn_entered_t_s = obs.t_s

            if turn_advanced:
                self._advance_field_turn(obs.t_s)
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
            ok_own = self._update_own_slots_from_obs(obs, turn_advanced=turn_advanced)
            if not ok_own and "own_slot_0" not in self.manual_overrides and "own_slot_1" not in self.manual_overrides:
                # Ignore stray background-matched frame with zero ally cards
                self.prev_state = "TURN_DECISION"
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason=self.choice_reason,
                    advice_status=self.advice_status,
                    pending_reason=self.pending_reason,
                    resolving_menu=self.resolving_menu,
                )

            self._update_opp_slots_from_obs(obs, turn_advanced=turn_advanced)
            self.update_field_banner(obs.t_s, obs.field_banner)
            self._enforce_manual_overrides()
            self._last_decision_t_s = obs.t_s
            self._has_received_anim_since_decision = False
            self._saw_battle_log_since_decision = False
            self.choice_reason = "TURN_DECISION"
            self.prev_state = "TURN_DECISION"

            # Gate on corroborated physical slots!
            alive_brought = self._alive_own_brought_count()
            known_own = sum(1 for s in self.own_slots if s.has_occupant)
            vacant_own = sum(1 for s in self.own_slots if s.status == "CONFIRMED_VACANT")
            known_opp = sum(1 for s in self.opp_slots if s.has_occupant)

            if alive_brought >= 2 and known_own < 2 and not self._singles():
                self.advice_status = "pending"
                self.pending_reason = "waiting_for_both_ally_slots"
                self.resolving_menu = "COMMAND_MENU"
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason="TURN_DECISION",
                    advice_status="pending",
                    pending_reason=self.pending_reason,
                    resolving_menu=self.resolving_menu,
                    clear_advice=turn_advanced,
                )
            if known_own == 0 or (known_own + vacant_own < 2 and alive_brought < 2):
                self.advice_status = "pending"
                self.pending_reason = "waiting_for_ally_slot_confirmation"
                self.resolving_menu = "COMMAND_MENU"
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason="TURN_DECISION",
                    advice_status="pending",
                    pending_reason=self.pending_reason,
                    resolving_menu=self.resolving_menu,
                    clear_advice=turn_advanced,
                )
            if known_opp == 0:
                self.advice_status = "pending"
                self.pending_reason = "waiting_for_opponent_slots"
                self.resolving_menu = "COMMAND_MENU"
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason="TURN_DECISION",
                    advice_status="pending",
                    pending_reason=self.pending_reason,
                    resolving_menu=self.resolving_menu,
                    clear_advice=turn_advanced,
                )
            # A turn's first decision waits for each ally's HP to be read on this menu, so a misread
            # first frame does not publish last turn's HP (one extra frame; never past OWN_HP_FRESH_WAIT_S).
            decided_this_turn = self._last_decision_phase == "TURN_DECISION" and self._last_decision_turn == self.turn
            if (
                not decided_this_turn
                and self._own_hp_unread_this_turn()
                and (obs.t_s - self._turn_entered_t_s) < OWN_HP_FRESH_WAIT_S
            ):
                self.advice_status = "pending"
                self.pending_reason = "waiting_for_own_hp_read"
                self.resolving_menu = "COMMAND_MENU"
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason="TURN_DECISION",
                    advice_status="pending",
                    pending_reason=self.pending_reason,
                    resolving_menu=self.resolving_menu,
                    clear_advice=turn_advanced,
                )

            sig = self._compute_decision_sig("TURN_DECISION")
            changed = sig != self._last_emitted_sig
            rev_reason: str | None = None
            if changed:
                if self._last_decision_phase == "TURN_DECISION" and self._last_decision_turn == self.turn:
                    rev_reason = "corroborated_state_update"
                else:
                    rev_reason = "new_turn_decision"
                self.decision_rev += 1
                self._last_emitted_sig = sig
                self._last_decision_phase = "TURN_DECISION"
                self._last_decision_turn = self.turn
            self.advice_status = "ready"
            self.pending_reason = None
            self.resolving_menu = None
            return DecisionSnapshot(
                battle_index=self.battle_index,
                turn=self.turn,
                decision_rev=self.decision_rev,
                physical_screen=screen,
                choice_reason="TURN_DECISION",
                advice_status="ready",
                revision_reason=rev_reason,
                should_recommend=changed,
                recommend_phase="TURN_DECISION",
                acting_slots=self._acting_slot_labels("TURN_DECISION"),
                slot_signature=sig,
            )

        # 4) MOVE_SELECTION / TARGET_SELECTION (mid-turn submenu: lock steady!)
        if screen in ("MOVE_SELECTION", "TARGET_SELECTION") and not self.battle_over:
            if self._saw_battle_log_since_decision and any(s.has_occupant for s in self.own_slots):
                # Battle-log lines since the last menu mean that decision resolved, and the move list only
                # opens from the next command menu: this frame is a misread or the menu fading in. Leave the
                # turn evidence alone so that menu still starts a new turn (Dec 8 23:25 B6: one such frame at
                # 3089 s kept the counter on T7 after Basculegion's replacement, one turn behind from then on).
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason=self.choice_reason,
                    advice_status=self.advice_status,
                    pending_reason=self.pending_reason,
                    resolving_menu=self.resolving_menu,
                )
            self._last_decision_t_s = obs.t_s
            self._anim_streak_count = 0
            self.prev_state = screen
            held = self._release_held_turn_decision(screen)
            if held is not None:
                return held
            # If a brief fade frame expired advice mid-selection with no battle log, restore ready cleanly
            if (
                self.advice_status == "expired"
                and self._last_decision_phase == "TURN_DECISION"
                and self._last_decision_turn == self.turn
                and not self._saw_battle_log_since_decision
            ):
                self.advice_status = "ready"
                self.choice_reason = "TURN_DECISION"
            # Only seed if started mid-turn with no active slots yet
            if not any(s.has_occupant for s in self.own_slots) and (obs.own_slots[0] or obs.own_slots[1]):
                self._update_own_slots_from_obs(obs, turn_advanced=False)
                self._update_opp_slots_from_obs(obs, turn_advanced=False)
                self._enforce_manual_overrides()
                if sum(1 for s in self.own_slots if s.has_occupant) >= 1 and sum(1 for s in self.opp_slots if s.has_occupant) >= 1:
                    sig = self._compute_decision_sig("TURN_DECISION")
                    if sig != self._last_emitted_sig:
                        self.decision_rev += 1
                        self._last_emitted_sig = sig
                        self._last_decision_phase = "TURN_DECISION"
                        self._last_decision_turn = max(1, self.turn)
                        self.choice_reason = "TURN_DECISION"
                        self.advice_status = "ready"
                        return DecisionSnapshot(
                            battle_index=self.battle_index,
                            turn=max(1, self.turn),
                            decision_rev=self.decision_rev,
                            physical_screen=screen,
                            choice_reason="TURN_DECISION",
                            advice_status="ready",
                            revision_reason="mid_turn_seed",
                            should_recommend=True,
                            recommend_phase="TURN_DECISION",
                            acting_slots=self._acting_slot_labels("TURN_DECISION"),
                            slot_signature=sig,
                        )
            return DecisionSnapshot(
                battle_index=self.battle_index,
                turn=self.turn,
                decision_rev=self.decision_rev,
                physical_screen=screen,
                choice_reason=self.choice_reason,
                advice_status=self.advice_status,
                pending_reason=self.pending_reason,
                resolving_menu=self.resolving_menu,
                acting_slots=self._acting_slot_labels("TURN_DECISION"),
            )

        # 5) PARTY_SCREEN — disambiguate VOLUNTARY_SWITCH_MENU vs TRUE FORCE_SWITCH!
        if screen == "PARTY_SCREEN" and not self.battle_over:
            self.in_battle = True
            self._last_decision_t_s = obs.t_s
            self._anim_streak_count = 0
            top_two_fainted = False
            top_rows = (1,) if self._singles() else (1, 2)  # party rows that are active slots
            valid_rows: list[PartyRowObservation] = []
            for row in obs.party_rows:
                if row.species_id in self.own_by_id:
                    exp_mx = self.own_by_id[row.species_id].max_hp
                    if row.max_hp == exp_mx:
                        valid_rows.append(row)
                        self._ensure_brought(row.species_id)
                        self.own_hp[row.species_id] = (row.hp, exp_mx)
                        self._own_hp_party_t[row.species_id] = obs.t_s
                        if row.hp == 0:
                            self.own_fainted.add(row.species_id)
                            self._clear_mon_field_state(row.species_id, is_opp=False)
                            if row.slot_index in top_rows:
                                top_two_fainted = True

            # Reconcile active slots vs bench using white ACTIVE card detection (fixes mid-turn
            # switches where Champions 1.3.0 shows the active mon in row 3/4 and bench in row 1/2!).
            # Guard: never evict live active occupants when zero active cards were detected unless
            # both top-2 rows actually fainted (prevents fade/sprite-occlusion frames from wiping boosts!).
            has_card_flags = any(r.is_active_card is not None for r in valid_rows)
            if has_card_flags:
                active_alive_ids = [r.species_id for r in valid_rows if r.is_active_card is True and r.hp > 0]
                top_two_both_fainted = sum(1 for r in valid_rows if r.slot_index in top_rows and r.hp == 0) >= 2
                has_live_active_now = any(
                    sl.species_id
                    and sl.species_id not in self.own_fainted
                    and self.own_hp.get(sl.species_id, (1, 1))[0] > 0
                    for sl in self.own_slots
                )
                if not active_alive_ids and not top_two_both_fainted and has_live_active_now:
                    has_card_flags = False
            pending_pivots = set(self._pending_pivot_species) if not obs.party_has_back_button else set()
            if has_card_flags:
                active_alive_ids = [r.species_id for r in valid_rows if r.is_active_card is True and r.hp > 0]
                bench_alive_ids = {r.species_id for r in valid_rows if r.is_active_card is False and r.hp > 0}
                fainted_row_ids = [r.species_id for r in valid_rows if r.hp == 0]
                # Evict any mon confirmed to be sitting on the purple bench from own_slots —
                # EXCEPT a pending pivot mon (Parting Shot / U-turn / Volt Switch / Flip Turn) whose
                # slot needs forced replacement on this PARTY_SCREEN!
                for sl in self.own_slots:
                    if sl.species_id in bench_alive_ids:
                        self._clear_mon_field_state(sl.species_id, is_opp=False)
                        if sl.species_id in pending_pivots:
                            continue
                        sl.species_id = None
                        sl.raw_species_id = None
                        sl.status = "UNINITIALIZED"
                # Place white-card active alive mons into own_slots (preserving existing slot index)
                for sp_act in active_alive_ids:
                    if any(sl.species_id == sp_act for sl in self.own_slots):
                        continue
                    target_sl = next((sl for sl in self.own_slots if sl.species_id is None), None)
                    if target_sl is None:
                        # Prefer displacing a fainted slot only if >1 active alive mon needs a slot
                        target_sl = next(
                            (sl for sl in self.own_slots if sl.species_id not in active_alive_ids and sl.species_id not in fainted_row_ids and sl.species_id not in pending_pivots),
                            None,
                        )
                    if target_sl is not None:
                        target_sl.species_id = sp_act
                        target_sl.raw_species_id = sp_act
                        target_sl.status = "OCCUPIED"
                        target_sl.last_seen_t_s = obs.t_s
                # Fill any still-empty slot with fainted top-2 row (needs forced replacement!)
                for r in valid_rows:
                    if r.slot_index in top_rows and r.hp == 0:
                        if not any(sl.species_id == r.species_id for sl in self.own_slots):
                            sl = self.own_slots[r.slot_index - 1]
                            if sl.species_id is None:
                                sl.species_id = r.species_id
                                sl.raw_species_id = r.species_id
                                sl.status = "OCCUPIED"
                                sl.last_seen_t_s = obs.t_s
                # Ensure any pending pivot mon occupies its physical slot so FORCE_SWITCH targets the right slot
                for sp_piv in pending_pivots:
                    if sp_piv in self.own_by_id and not any(sl.species_id == sp_piv for sl in self.own_slots):
                        pref_idx = self._last_own_recalled_slot
                        target_sl = (
                            self.own_slots[pref_idx]
                            if pref_idx in (0, 1) and self.own_slots[pref_idx].species_id is None
                            else next((sl for sl in self.own_slots if sl.species_id is None), None)
                        )
                        if target_sl is not None:
                            target_sl.species_id = sp_piv
                            target_sl.raw_species_id = sp_piv
                            target_sl.status = "OCCUPIED"
                            target_sl.last_seen_t_s = obs.t_s
            else:
                # Backward-compatible path for unit tests without card-color flags
                for row in valid_rows:
                    if row.slot_index in top_rows:
                        sl = self.own_slots[row.slot_index - 1]
                        if sl.species_id is None or sl.species_id == row.species_id:
                            sl.species_id = row.species_id
                            sl.status = "OCCUPIED"
                            sl.last_seen_t_s = obs.t_s

            # Sync opponent 0% fainted badges shown on right column of PARTY_SCREEN (catches nicknames!).
            # Guard: never mark fainted if a live HP bar (1..100%) is simultaneously visible on that row
            # (e.g. dark "The Pokémon can't be switched out!" toast over Row 6), nor on blank fade frames.
            manual_opp_fnt_p = set(self.manual_overrides.get("opp_fainted") or ())
            if len(valid_rows) >= 2:
                for opp_idx in obs.party_opp_fainted_indices:
                    if opp_idx in obs.party_opp_hp_percents:
                        continue
                    if 0 <= opp_idx < len(self.enemy_team):
                        opp_sp = self.enemy_team[opp_idx]
                        if opp_sp and opp_sp != "unknown" and opp_sp not in self.opp_fainted:
                            self.opp_fainted.add(opp_sp)
                            self.opp_hp[opp_sp] = 0
                            self._clear_mon_field_state(opp_sp, is_opp=True)
                            self._add_event(obs.t_s, "faint", f"Opponent {opp_sp} confirmed 0% on party screen")

            # Sync live opponent HP% from revealed right-column bars on PARTY_SCREEN so FORCE_SWITCH
            # does not evaluate replacements using stale pre-turn opponent HP (and self-heal false faints!).
            for opp_idx, hp_pct in obs.party_opp_hp_percents.items():
                if 0 <= opp_idx < len(self.enemy_team):
                    opp_sp = self.enemy_team[opp_idx]
                    if opp_sp and opp_sp != "unknown" and 1 <= int(hp_pct) <= 100:
                        if opp_sp in self.opp_fainted and opp_sp not in manual_opp_fnt_p and opp_idx not in obs.party_opp_fainted_indices:
                            self.opp_fainted.discard(opp_sp)
                            self._add_event(obs.t_s, "un_faint", f"Opponent {opp_sp} visibly alive on party screen ({int(hp_pct)}%) — cleared false faint")
                        if opp_sp not in self.opp_fainted:
                            self.opp_hp[opp_sp] = int(hp_pct)
                            self.opp_hp_exact[opp_sp] = True

            # Ingest menu-verified Moves & More PP when visible
            for sp_id, pp_map in obs.party_move_pp.items():
                if sp_id in self.own_move_pp:
                    for mid, pair in pp_map.items():
                        self.own_move_pp[sp_id][mid] = pair
                        self.own_move_pp_provenance[sp_id][mid] = "menu_verified"

            self._enforce_manual_overrides()
            active_fainted = top_two_fainted or any(
                s.species_id is not None
                and (s.species_id in self.own_fainted or self.own_hp.get(s.species_id, (1, 1))[0] <= 0)
                for s in self.own_slots
            )
            is_true_force_switch = (active_fainted or bool(self._pending_pivot_species)) and not obs.party_has_back_button
            # A forced replacement's party rows show the HP the next turn starts with; a peek, this turn's.
            for row in valid_rows:
                self._own_hp_party_turn[row.species_id] = self.turn + (1 if is_true_force_switch else 0)

            rows_read = {r.species_id for r in obs.party_rows if r.species_id in self.own_by_id}
            wait_reason = None
            if is_true_force_switch and self._singles() and not self._reconcile_singles_pivot(obs):
                # A confirmed departure makes the previous matchup invalid even on a complete party read.
                wait_reason = "waiting_for_opponent_replacement"
            elif (
                is_true_force_switch
                and len(rows_read) < len(self.own_brought)
                and self._fs_partial_deferred_turn != self.turn
                and not (self._last_decision_phase == "FORCE_SWITCH" and self._last_decision_turn == self.turn)
            ):
                # Wait one frame on entry. A row fading out after advice was issued is not a new wait.
                self._fs_partial_deferred_turn = self.turn
                wait_reason = "waiting_for_party_rows"
            self._sync_active_lists()
            if wait_reason:
                self.choice_reason = "FORCE_SWITCH"
                self.prev_state = "FORCE_SWITCH"
                self.advice_status = "pending"
                self.pending_reason = wait_reason
                self.resolving_menu = "PARTY_SCREEN"
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason="FORCE_SWITCH",
                    advice_status="pending",
                    pending_reason=self.pending_reason,
                    resolving_menu=self.resolving_menu,
                    clear_advice=wait_reason == "waiting_for_opponent_replacement",
                )

            if is_true_force_switch:
                self.choice_reason = "FORCE_SWITCH"
                self.prev_state = "FORCE_SWITCH"
                sig = self._compute_decision_sig("FORCE_SWITCH")
                changed = sig != self._last_emitted_sig
                if changed:
                    self.decision_rev += 1
                    self._last_emitted_sig = sig
                    self._last_decision_phase = "FORCE_SWITCH"
                    self._last_decision_turn = self.turn
                self.advice_status = "ready"
                self.pending_reason = None
                self.resolving_menu = None
                return DecisionSnapshot(
                    battle_index=self.battle_index,
                    turn=self.turn,
                    decision_rev=self.decision_rev,
                    physical_screen=screen,
                    choice_reason="FORCE_SWITCH",
                    advice_status="ready",
                    revision_reason="forced_replacement" if changed else None,
                    should_recommend=changed,
                    recommend_phase="FORCE_SWITCH",
                    acting_slots=self._acting_slot_labels("FORCE_SWITCH"),
                    slot_signature=sig,
                )

            # Voluntary party peek / switch menu (B Back visible or both actives alive):
            # NEVER overwrite choice_reason as FORCE_SWITCH or emit a duplicate rec!
            self.prev_state = "PARTY_SCREEN"
            held = self._release_held_turn_decision(screen)
            if held is not None:
                return held  # the party rows just gave fresh HP for the held decision
            self.choice_reason = "VOLUNTARY_SWITCH_MENU"
            return DecisionSnapshot(
                battle_index=self.battle_index,
                turn=self.turn,
                decision_rev=self.decision_rev,
                physical_screen=screen,
                choice_reason="VOLUNTARY_SWITCH_MENU",
                advice_status=self.advice_status,
                pending_reason=self.pending_reason,
                resolving_menu=self.resolving_menu,
                acting_slots=self._acting_slot_labels("TURN_DECISION"),
            )

        # 6) ANIMATION / in-battle UNKNOWN / LOADING -> read logs/popups & expire obsolete advice!
        if screen == "ANIMATION" or (
            screen == "UNKNOWN" and (self.in_battle or bool(self.enemy_team)) and not self.battle_over
        ):
            prev_log = self._last_norm_log
            self._process_log_and_popups_state_machine(obs)
            self._enforce_manual_overrides()
            got_new_log = (
                bool(obs.log_text)
                and self._last_norm_log != prev_log
                and self._is_turn_evidence_log(obs.log_text)
            )
            if got_new_log:
                self._saw_battle_log_since_decision = True
                self._last_new_log_t_s = obs.t_s
            if screen == "ANIMATION":
                self._anim_streak_count += 1
            else:
                self._anim_streak_count = 0

            dt_since_menu = obs.t_s - self._last_decision_t_s
            if not got_new_log and dt_since_menu >= 0.85:
                # Left the menu (move list read as UNKNOWN) while a decision waited for an HP read.
                held = self._release_held_turn_decision(screen)
                if held is not None:
                    self.prev_state = screen
                    return held
            is_brief_menu_fade = (
                screen == "ANIMATION"
                and self._last_decision_phase == "TURN_DECISION"
                and not got_new_log
                and self._anim_streak_count < 2
                and 0.0 <= dt_since_menu < 0.85
            )
            if not is_brief_menu_fade and (screen == "ANIMATION" or got_new_log or dt_since_menu >= 1.5):
                # Without a battle-log line (or a long gap) this may be a misread menu frame: hide the
                # advice (expired) but keep it, so the same turn's menu brings it back instead of a
                # phantom new turn re-issuing it. Log evidence clears it as before.
                resolved = (
                    self._last_decision_phase != "TURN_DECISION"
                    or got_new_log
                    or self._saw_battle_log_since_decision
                    or dt_since_menu >= TURN_ADVANCE_NO_LOG_GAP_S
                )
                if resolved:
                    self._published_play = None
                    self._has_received_anim_since_decision = True
                if self.in_battle or self.advice_status in ("ready", "pending"):
                    self.advice_status = "expired"
                    self.choice_reason = "NONE"
                    self.pending_reason = None
                    self.resolving_menu = None
                    self.prev_state = screen
                    return DecisionSnapshot(
                        battle_index=self.battle_index,
                        turn=self.turn,
                        decision_rev=self.decision_rev,
                        physical_screen=screen,
                        choice_reason="NONE",
                        advice_status="expired",
                        clear_advice=resolved,
                    )

        self.prev_state = screen
        if not self.in_battle and not self.enemy_team:
            self.advice_status = "idle"
        return DecisionSnapshot(
            battle_index=self.battle_index,
            turn=self.turn,
            decision_rev=self.decision_rev,
            physical_screen=screen,
            choice_reason=self.choice_reason,
            advice_status=self.advice_status,
            pending_reason=self.pending_reason,
            resolving_menu=self.resolving_menu,
        )

    def _enforce_manual_overrides(self) -> None:
        """Re-apply sticky operator manual overrides after CV updates so polling never clobbers them."""
        ov = self.manual_overrides
        self._enforce_format_slots()
        if not ov:
            return
        if "weather" in ov:
            self.weather = ov["weather"]
        if "terrain" in ov:
            self.terrain = ov["terrain"]
        if "trick_room" in ov:
            self.trick_room = bool(ov["trick_room"])
        if "own_mega_used" in ov:
            self.own_mega_used = bool(ov["own_mega_used"])
        if "own_side_conditions" in ov:
            self.own_side_conditions = set(ov["own_side_conditions"])
        if "own_brought" in ov:
            self.own_brought = [sp for sp in ov["own_brought"] if sp in self.own_by_id][:self._brought_size()]
        if "own_fainted" in ov:
            forced_fnt = {sp for sp in ov["own_fainted"] if sp in self.own_by_id}
            # Respect explicit operator fainted set (both additions and un-faints)
            for m in self.own_specs:
                sp = m.species_id
                if sp in forced_fnt:
                    self.own_fainted.add(sp)
                    self.own_hp[sp] = (0, m.max_hp)
                elif sp in self.own_fainted:
                    self.own_fainted.discard(sp)
                    if self.own_hp.get(sp, (0, m.max_hp))[0] <= 0:
                        self.own_hp[sp] = (m.max_hp, m.max_hp)
        if "enemy_team" in ov:
            self.enemy_team = list(ov["enemy_team"])[:6]
        if "opp_fainted" in ov:
            forced_opp_fnt = {str(sp) for sp in ov["opp_fainted"] if sp}
            for sp in list(self.opp_fainted):
                if sp not in forced_opp_fnt:
                    self.opp_fainted.discard(sp)
                    if self.opp_hp.get(sp, 0) <= 0:
                        self.opp_hp[sp] = 100
            for sp in forced_opp_fnt:
                self.opp_fainted.add(sp)
                self.opp_hp[sp] = 0
                self._clear_mon_field_state(sp, is_opp=True)
        for idx in (0, 1):
            key = f"own_slot_{idx}"
            if key in ov:
                cfg = ov[key]
                sl = self.own_slots[idx]
                st = str(cfg.get("status") or "OCCUPIED")
                sp = cfg.get("species_id")
                if st == "CONFIRMED_VACANT" or not sp:
                    sl.status = "CONFIRMED_VACANT"
                    sl.species_id = None
                    sl.raw_species_id = None
                    sl.vacant_reason = "manual_override"
                elif sp in self.own_by_id:
                    sl.status = "OCCUPIED"
                    sl.species_id = sp
                    sl.raw_species_id = sp
                    sl.vacant_reason = None
                    self._ensure_brought(sp)
                    if cfg.get("hp") is not None:
                        exp_mx = self.own_by_id[sp].max_hp
                        hp_val = max(0, min(exp_mx, int(cfg["hp"])))
                        self.own_hp[sp] = (hp_val, exp_mx)
                        if hp_val == 0:
                            self.own_fainted.add(sp)
                        else:
                            self.own_fainted.discard(sp)
        for idx in (0, 1):
            key = f"opp_slot_{idx}"
            if key in ov:
                cfg = ov[key]
                sl = self.opp_slots[idx]
                st = str(cfg.get("status") or "OCCUPIED")
                sp = cfg.get("species_id")
                if st == "CONFIRMED_VACANT" or not sp:
                    sl.status = "CONFIRMED_VACANT"
                    sl.species_id = None
                    sl.raw_species_id = None
                    sl.vacant_reason = "manual_override"
                else:
                    sl.status = "HIDDEN_COMMANDER" if st == "HIDDEN_COMMANDER" else "OCCUPIED"
                    sl.species_id = sp
                    sl.raw_species_id = sp
                    sl.vacant_reason = None
                    self._record_opp_confirmed(sp)
                    if sp not in self.enemy_team and len(self.enemy_team) < 6:
                        self.enemy_team.append(sp)
                    if cfg.get("hp_pct") is not None:
                        hp_p = max(0, min(100, int(cfg["hp_pct"])))
                        self.opp_hp[sp] = hp_p
                        self.opp_hp_exact[sp] = True
                        if hp_p == 0:
                            self.opp_fainted.add(sp)
                        else:
                            self.opp_fainted.discard(sp)
        if "opp_boosts" in ov:
            for sp, bmap in ov["opp_boosts"].items():
                clean = {k: int(v) for k, v in bmap.items() if int(v) != 0}
                if clean:
                    self.opp_boosts[sp] = clean
                else:
                    self.opp_boosts.pop(sp, None)
        if "opp_revealed_item" in ov:
            for sp, item_val in ov["opp_revealed_item"].items():
                if item_val:
                    self.opp_revealed_item[sp] = str(item_val)
                else:
                    self.opp_revealed_item.pop(sp, None)
        if "opp_revealed_ability" in ov:
            for sp, ab_val in ov["opp_revealed_ability"].items():
                if ab_val:
                    self.opp_revealed_ability[sp] = str(ab_val)
                else:
                    self.opp_revealed_ability.pop(sp, None)
        self._sync_active_lists()

    def apply_manual_override(self, payload: dict[str, Any], *, t_s: float = 0.0) -> DecisionSnapshot:
        """Apply a user manual override from the HUD and return a snapshot triggering recompute."""
        action = str(payload.get("action") or "").strip()
        ov = self.manual_overrides
        desc = action

        if action == "set_field":
            if "weather" in payload:
                w = payload["weather"]
                ov["weather"] = None if (w in (None, "", "None", "none")) else str(w)
                desc = f"weather={ov['weather'] or 'None'}"
            if "terrain" in payload:
                tr = payload["terrain"]
                ov["terrain"] = None if (tr in (None, "", "None", "none")) else str(tr)
                desc = f"terrain={ov['terrain'] or 'None'}"
            if "trick_room" in payload:
                ov["trick_room"] = bool(payload["trick_room"])
                desc = f"trick_room={ov['trick_room']}"
            if "own_mega_used" in payload:
                ov["own_mega_used"] = bool(payload["own_mega_used"])
                desc = f"own_mega_used={ov['own_mega_used']}"
            if "toggle_side_condition" in payload:
                sc = str(payload["toggle_side_condition"])
                cur = set(ov.get("own_side_conditions", self.own_side_conditions))
                if sc in cur:
                    cur.discard(sc)
                else:
                    cur.add(sc)
                ov["own_side_conditions"] = sorted(cur)
                desc = f"side_conditions={ov['own_side_conditions']}"
            elif "own_side_conditions" in payload:
                ov["own_side_conditions"] = sorted({str(x) for x in (payload["own_side_conditions"] or []) if x})
                desc = f"side_conditions={ov['own_side_conditions']}"

        elif action == "set_own_slot":
            idx = 0 if int(payload.get("slot_index", 0)) == 0 else 1
            st = str(payload.get("status") or "OCCUPIED")
            sp_raw = payload.get("species_id")
            sp = to_id(str(sp_raw)) if sp_raw else None
            if st == "CONFIRMED_VACANT" or not sp:
                ov[f"own_slot_{idx}"] = {"status": "CONFIRMED_VACANT", "species_id": None, "hp": None}
                desc = f"own_slot_{idx}=VACANT"
            elif sp in self.own_by_id:
                hp_val = payload.get("hp")
                if hp_val is not None and hp_val != "":
                    hp_int: int | None = max(0, min(self.own_by_id[sp].max_hp, int(hp_val)))
                else:
                    hp_int = self.own_hp.get(sp, (self.own_by_id[sp].max_hp, self.own_by_id[sp].max_hp))[0]
                # Avoid duplicate species across both ally slots by swapping if needed
                other_idx = 1 - idx
                if self.own_slots[other_idx].species_id == sp:
                    prev_here = self.own_slots[idx].species_id
                    if prev_here and prev_here != sp:
                        ov[f"own_slot_{other_idx}"] = {
                            "status": "OCCUPIED",
                            "species_id": prev_here,
                            "hp": self.own_hp.get(prev_here, (self.own_by_id[prev_here].max_hp, self.own_by_id[prev_here].max_hp))[0],
                        }
                    else:
                        ov.pop(f"own_slot_{other_idx}", None)
                        self.own_slots[other_idx].status = "UNINITIALIZED"
                        self.own_slots[other_idx].species_id = None
                ov[f"own_slot_{idx}"] = {"status": "OCCUPIED", "species_id": sp, "hp": hp_int}
                # Ensure species isn't marked fainted in own_fainted override if hp > 0
                if "own_fainted" in ov and hp_int and hp_int > 0:
                    ov["own_fainted"] = [x for x in ov["own_fainted"] if x != sp]
                desc = f"own_slot_{idx}={sp} ({hp_int})"

        elif action == "set_own_brought":
            ids = [to_id(str(x)) for x in (payload.get("species_ids") or []) if to_id(str(x)) in self.own_by_id]
            dedup = list(dict.fromkeys(ids))[:self._brought_size()]
            ov["own_brought"] = dedup
            desc = f"own_brought={dedup}"

        elif action == "toggle_own_fainted":
            sp = to_id(str(payload.get("species_id") or ""))
            if sp in self.own_by_id:
                cur = set(ov.get("own_fainted", self.own_fainted))
                if sp in cur:
                    cur.discard(sp)
                else:
                    cur.add(sp)
                ov["own_fainted"] = sorted(cur)
                desc = f"own_fainted={ov['own_fainted']}"

        elif action == "set_opp_slot":
            idx = 0 if int(payload.get("slot_index", 0)) == 0 else 1
            st = str(payload.get("status") or "OCCUPIED")
            sp_raw = payload.get("species_id")
            sp = to_id(str(sp_raw)) if sp_raw else None
            if st == "CONFIRMED_VACANT" or not sp:
                ov[f"opp_slot_{idx}"] = {"status": "CONFIRMED_VACANT", "species_id": None, "hp_pct": None}
                desc = f"opp_slot_{idx}=VACANT"
            else:
                hp_val = payload.get("hp_pct")
                hp_pct = max(0, min(100, int(hp_val))) if (hp_val is not None and hp_val != "") else self.opp_hp.get(sp, 100)
                other_idx = 1 - idx
                if self.opp_slots[other_idx].species_id == sp:
                    ov.pop(f"opp_slot_{other_idx}", None)
                    self.opp_slots[other_idx].status = "UNINITIALIZED"
                    self.opp_slots[other_idx].species_id = None
                ov[f"opp_slot_{idx}"] = {"status": st, "species_id": sp, "hp_pct": hp_pct}
                if "opp_fainted" in ov and hp_pct > 0:
                    ov["opp_fainted"] = [x for x in ov["opp_fainted"] if x != sp]
                desc = f"opp_slot_{idx}={sp} ({hp_pct}%)"

        elif action == "set_enemy_team_slot":
            idx = int(payload.get("index", 0))
            sp = to_id(str(payload.get("species_id") or ""))
            if 0 <= idx < 6 and sp:
                team = list(ov.get("enemy_team", self.enemy_team))
                while len(team) < 6:
                    team.append("unknown")
                team[idx] = sp
                ov["enemy_team"] = team
                desc = f"enemy_team[{idx}]={sp}"

        elif action == "toggle_opp_fainted":
            sp = to_id(str(payload.get("species_id") or ""))
            if sp:
                cur = set(ov.get("opp_fainted", self.opp_fainted))
                if sp in cur:
                    cur.discard(sp)
                else:
                    cur.add(sp)
                ov["opp_fainted"] = sorted(cur)
                desc = f"opp_fainted={ov['opp_fainted']}"

        elif action == "set_opp_boost":
            sp = to_id(str(payload.get("species_id") or ""))
            stat = str(payload.get("stat") or "").lower()
            if sp and stat in ("atk", "def", "spa", "spd", "spe"):
                all_b = {k: dict(v) for k, v in ov.get("opp_boosts", {}).items()}
                cur_b = dict(self.opp_boosts.get(sp, {}))
                cur_b.update(all_b.get(sp, {}))
                if "value" in payload and payload["value"] is not None:
                    nv = max(-6, min(6, int(payload["value"])))
                else:
                    nv = max(-6, min(6, cur_b.get(stat, 0) + int(payload.get("delta", 0))))
                if nv == 0:
                    cur_b.pop(stat, None)
                else:
                    cur_b[stat] = nv
                all_b[sp] = cur_b
                ov["opp_boosts"] = all_b
                desc = f"opp_boost[{sp}].{stat}={nv}"

        elif action == "set_opp_meta":
            sp = to_id(str(payload.get("species_id") or ""))
            if sp:
                if "item" in payload:
                    items_ov = dict(ov.get("opp_revealed_item", {}))
                    items_ov[sp] = str(payload["item"]).strip() if payload["item"] else ""
                    ov["opp_revealed_item"] = items_ov
                    desc = f"opp_item[{sp}]={items_ov[sp] or 'None'}"
                if "ability" in payload:
                    abs_ov = dict(ov.get("opp_revealed_ability", {}))
                    abs_ov[sp] = str(payload["ability"]).strip() if payload["ability"] else ""
                    ov["opp_revealed_ability"] = abs_ov
                    desc = f"opp_ability[{sp}]={abs_ov[sp] or 'None'}"

        elif action == "clear_override":
            key = str(payload.get("key") or "all")
            if key == "all":
                ov.clear()
                desc = "cleared all manual overrides"
            else:
                ov.pop(key, None)
                desc = f"cleared override {key}"

        self._enforce_manual_overrides()
        self._add_event(t_s, "override", f"Manual override: {desc}")
        self._published_play = None

        # Decide which recommendation phase to recompute right now
        if self.physical_screen == "TEAM_PREVIEW" or self.choice_reason == "TEAM_PREVIEW":
            rec_phase: str | None = "TEAM_PREVIEW"
            c_reason: ChoiceReason = "TEAM_PREVIEW"
        elif self.choice_reason == "FORCE_SWITCH":
            rec_phase = "FORCE_SWITCH"
            c_reason = "FORCE_SWITCH"
        elif any(s.has_occupant for s in self.own_slots) and any(s.has_occupant for s in self.opp_slots):
            rec_phase = "TURN_DECISION"
            c_reason = "TURN_DECISION"
            self.in_battle = True
            self.turn = max(1, self.turn)
        elif len([s for s in self.enemy_team if s != "unknown"]) >= 4:
            rec_phase = "TEAM_PREVIEW"
            c_reason = "TEAM_PREVIEW"
        else:
            rec_phase = None
            c_reason = self.choice_reason

        if rec_phase is not None:
            sig = self._compute_decision_sig(rec_phase)
            self.decision_rev += 1
            self._last_emitted_sig = sig
            self._last_decision_phase = rec_phase
            self._last_decision_turn = 0 if rec_phase == "TEAM_PREVIEW" else max(1, self.turn)
            self.choice_reason = c_reason
            self.advice_status = "ready"
            self.pending_reason = None
            self.resolving_menu = None
            return DecisionSnapshot(
                battle_index=self.battle_index,
                turn=self.turn,
                decision_rev=self.decision_rev,
                physical_screen=self.physical_screen,
                choice_reason=c_reason,
                advice_status="ready",
                revision_reason="manual_override",
                should_recommend=True,
                recommend_phase=rec_phase,
                acting_slots=self._acting_slot_labels(rec_phase),
                slot_signature=sig,
            )

        return DecisionSnapshot(
            battle_index=self.battle_index,
            turn=self.turn,
            decision_rev=self.decision_rev,
            physical_screen=self.physical_screen,
            choice_reason=self.choice_reason,
            advice_status=self.advice_status,
            pending_reason=self.pending_reason,
            resolving_menu=self.resolving_menu,
        )

    def to_public_dict(self) -> dict[str, Any]:
        base = super().to_public_dict()
        base["physical_screen"] = self.physical_screen
        base["choice_reason"] = self.choice_reason
        base["advice_status"] = self.advice_status
        base["pending_reason"] = self.pending_reason
        base["resolving_menu"] = self.resolving_menu
        base["decision_rev"] = self.decision_rev
        base["battle_format"] = self.battle_format
        base["own_brought"] = list(self.own_brought)
        base["own_fainted"] = sorted(self.own_fainted)
        base["opp_fainted"] = sorted(self.opp_fainted)
        base["manual_overrides"] = dict(self.manual_overrides)
        base["field_effects"] = self.field_tracker.snapshot(max(1, self.turn))
        carried = set(self._own_hp_unread_this_turn()) if self.choice_reason == "TURN_DECISION" else set()
        base["own_slots"] = [
            {
                "slot_index": s.slot_index,
                "status": s.status,
                "species_id": s.species_id,
                "species": self.own_by_id[s.species_id].species if (s.species_id and s.species_id in self.own_by_id) else None,
                "hp": self.own_hp[s.species_id][0] if (s.species_id and s.species_id in self.own_hp) else None,
                "hp_carried": s.species_id in carried,
                "max_hp": self.own_hp[s.species_id][1] if (s.species_id and s.species_id in self.own_hp) else None,
                "vacant_reason": s.vacant_reason,
            }
            for s in self.own_slots
        ]
        base["opp_slots"] = [
            {
                "slot_index": s.slot_index,
                "status": s.status,
                "species_id": s.species_id,
                "species": self.dex.get("species", {}).get(s.species_id, {}).get("name", s.species_id.title())
                if s.species_id
                else None,
                "hp_pct": self.opp_hp.get(s.species_id, 100) if s.species_id else None,
                "vacant_reason": s.vacant_reason,
            }
            for s in self.opp_slots
        ]
        return base
