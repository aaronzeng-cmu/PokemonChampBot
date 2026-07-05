"""Computer vision perception: state detection and OCR data extraction."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from poke_env.data import to_id_str

from src.cv_bridge.action_executor import load_ui_coordinates
from src.cv_bridge.log_ocr_preprocess import LogFrameBuffer
from src.cv_bridge.ocr_utils import (
    get_hp_percentage_from_bar,
    hp_bar_present,
    parse_hp_percent,
    parse_hp_text,
    read_battle_log_lines,
    read_text_lines,
)
from src.cv_bridge.sprite_matcher import SpriteMatcher, _norm_species, mega_forms_in_vocab
from src.cv_bridge.template_bootstrap import ensure_templates

_SPECIES_CLS_WEIGHTS = (
    Path(__file__).resolve().parent / "assets" / "species_cls.pt"
)

# EasyOCR confidence floors. Junk on an inactive region scores < ~0.25; real text
# scores > ~0.7. HP digits can dip (~0.5 on a tight slot) so HP is gated lightly.
_LOG_MIN_CONF = 0.40
_POPUP_MIN_CONF = 0.35
_HP_MIN_CONF = 0.20
# Min fraction of the force-switch anchor region filled by the red name-pill
# colour to treat the screen as the party / force-switch list. Party screens
# read ~0.80; command/move menus read <0.05, so 0.40 is a wide safety margin.
_FORCE_SWITCH_ANCHOR_MIN_RED = 0.40


def _default_recognizer():
    """CNN species recognizer (pHash fallback) when trained weights exist."""
    if _SPECIES_CLS_WEIGHTS.is_file():
        from src.cv_bridge.species_classifier import SpeciesRecognizer

        return SpeciesRecognizer(weights=_SPECIES_CLS_WEIGHTS)
    return SpriteMatcher()


def _resolve_ocr_gpu(ocr_gpu: bool | None) -> bool:
    """Default EasyOCR to GPU when CUDA is available; honor an explicit override."""
    if ocr_gpu is not None:
        return ocr_gpu
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False

GameState = Literal[
    "UNKNOWN",
    "IDLE",
    "LOADING",
    "COMMUNICATING",
    "TEAM_PREVIEW",
    "TURN_DECISION",
    "MOVE_SELECTION",
    "TARGET_SELECTION",
    "FORCE_SWITCH",
    "ANIMATION",
    "RESULTS",
    "BATTLE_INTRO",
]

_HP_FRACTION_RE = re.compile(r"(\d{1,3})\s*[/I|]\s*(\d{1,3})")

BattleFormatHint = Literal["singles", "doubles", "unknown"]

_DEFAULT_TEMPLATES = Path(__file__).resolve().parent / "templates"

# Search ROI keys in ui_coordinates shared.perception_regions (optional speedup).
_TEMPLATE_SEARCH_REGIONS: dict[str, str | None] = {
    "fight_button": "command_menu_fight_button",
    "pokemon_button": "command_menu_fight_button",
    "move_panel_anchor": "move_panel",
    "target_overlay_close": "target_overlay_panel",
    "teampreview_header": "teampreview_header",
    "results_continue": "results_bottom_buttons",
    "lobby_battle": None,
    "communicating_banner": "communicating_banner",
}

_TEMPLATE_STATE_MAP: dict[str, GameState] = {
    "target_overlay_close": "TARGET_SELECTION",
    "move_panel_anchor": "MOVE_SELECTION",
    "fight_button": "TURN_DECISION",
    "pokemon_button": "TURN_DECISION",
    "teampreview_header": "TEAM_PREVIEW",
    "results_continue": "RESULTS",
    "lobby_battle": "IDLE",
    "communicating_banner": "COMMUNICATING",
}

_STATE_CHECK_ORDER: tuple[str, ...] = (
    "communicating_banner",
    "target_overlay_close",
    "move_panel_anchor",
    "fight_button",
    "pokemon_button",
    "teampreview_header",
    "results_continue",
    "lobby_battle",
)

# Composite states: any template in group may trigger (e.g. Fight OR Pokemon menu).
_COMPOSITE_STATE_GROUPS: dict[GameState, tuple[str, ...]] = {
    "TURN_DECISION": ("fight_button", "pokemon_button"),
}

_NAME_REGION_EXPAND_UP = 44


@dataclass(frozen=True)
class TemplateMatch:
    name: str
    confidence: float
    state: GameState


@dataclass
class PerceptionResult:
    state: GameState
    state_confidence: float
    battle_format: BattleFormatHint
    template_match: str
    ocr: dict[str, Any] = field(default_factory=dict)
    raw_matches: list[TemplateMatch] = field(default_factory=list)


def _clean_species_text(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9\-'. ]+", " ", text).strip()
    tokens = [tok for tok in text.split() if len(tok) >= 3 and tok.lower() not in {"the", "max", "hp"}]
    if not tokens:
        return ""
    return tokens[0]


class PerceptionModule:
    """Detect UI state via template matching and extract battle text via OCR."""

    def __init__(
        self,
        *,
        coordinates: dict[str, Any] | None = None,
        templates_dir: Path | str | None = None,
        confidence_threshold: float = 0.85,
        ocr_enabled: bool = True,
        ocr_gpu: bool | None = None,
        sprite_matcher: SpriteMatcher | None = None,
    ):
        self.coords = coordinates or load_ui_coordinates()
        self.regions: dict[str, list[int]] = self.coords["shared"]["perception_regions"]
        self.teampreview_regions: dict[str, Any] = self.coords.get("teampreview", {})
        self.templates_dir = Path(templates_dir or _DEFAULT_TEMPLATES)
        ensure_templates(self.templates_dir)
        self.confidence_threshold = confidence_threshold
        self.ocr_enabled = ocr_enabled
        self.ocr_gpu = _resolve_ocr_gpu(ocr_gpu)
        self.sprite_matcher = sprite_matcher or _default_recognizer()
        self._templates = self._load_templates()
        self._ocr_reader: Any | None = None
        # Closed set of our own 6 species (poke-env ids). When set, our active
        # slots are matched only against these, and nameplate OCR is fuzzy-snapped
        # to one of them -- removing full-dex sprite confusions ("unknown").
        # Each closed set also carries the Mega/Primal forms of its members (mons
        # can Mega Evolve in-battle, changing the on-field sprite) plus a map back
        # to the roster identity (``floettemega`` -> ``floetteeternal``).
        self.own_team_species: list[str] = []
        self._own_team_keys: set[str] = set()
        self._own_mega_to_base: dict[str, str] = {}
        self.enemy_team_species: list[str] = []
        self._enemy_team_keys: set[str] = set()
        self._enemy_mega_to_base: dict[str, str] = {}
        self._log_frame_buffer = LogFrameBuffer()

    def reset_log_frame_buffer(self) -> None:
        """Clear temporal blend history (call when a new post-action log window opens)."""
        self._log_frame_buffer.clear()

    def _build_closed_set(
        self, species: list[str] | set[str] | None
    ) -> tuple[list[str], set[str], dict[str, str]]:
        """Normalize ids, widen with Mega/Primal forms, and map forms -> base."""
        ids = [to_id_str(str(s)) for s in (species or []) if str(s).strip()]
        base_keys = {s for s in ids if s and s != "unknown"}
        mega_map: dict[str, str] = {}
        if base_keys:
            try:
                vocab = (
                    self.sprite_matcher.known_species_ids()
                    if hasattr(self.sprite_matcher, "known_species_ids")
                    else set()
                )
                mega_map = mega_forms_in_vocab(base_keys, vocab)
            except Exception:  # vocab unavailable -> base-only closed set
                mega_map = {}
        keys = set(base_keys) | set(mega_map.keys())
        return ids, keys, mega_map

    def set_own_team(self, species: list[str] | set[str] | None) -> None:
        """Constrain our-side active identification to a known closed set."""
        ids, keys, mega_map = self._build_closed_set(species)
        self.own_team_species = ids
        self._own_team_keys = keys
        self._own_mega_to_base = mega_map

    def set_enemy_team(self, species: list[str] | set[str] | None) -> None:
        """Constrain enemy-active identification to their team-preview set."""
        ids, keys, mega_map = self._build_closed_set(species)
        self.enemy_team_species = ids
        self._enemy_team_keys = keys
        self._enemy_mega_to_base = mega_map

    @staticmethod
    def _canon_species(species_id: str, mega_to_base: dict[str, str]) -> str:
        """Map a recognized Mega/Primal form back to its roster base id."""
        if not species_id:
            return species_id
        return mega_to_base.get(_norm_species(species_id), species_id)

    def _load_templates(self) -> dict[str, np.ndarray]:
        templates: dict[str, np.ndarray] = {}
        for path in sorted(self.templates_dir.glob("*.png")):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None and image.size > 0:
                templates[path.stem] = image
        return templates

    def _get_ocr_reader(self) -> Any:
        if self._ocr_reader is None:
            import easyocr

            try:
                self._ocr_reader = easyocr.Reader(["en"], gpu=self.ocr_gpu, verbose=False)
            except Exception as exc:  # CUDA/driver issue -> degrade to CPU
                if self.ocr_gpu:
                    print(f"[perception] EasyOCR GPU init failed ({exc!r}); falling back to CPU")
                    self.ocr_gpu = False
                    self._ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
                else:
                    raise
            print(f"[perception] EasyOCR reader ready (gpu={self.ocr_gpu})")
        return self._ocr_reader

    def _crop_region(self, frame: np.ndarray, region_key: str) -> np.ndarray | None:
        spec = self.regions.get(region_key)
        if not spec or len(spec) != 4:
            return None
        return self._crop_box(frame, spec)

    @staticmethod
    def _crop_box(frame: np.ndarray, spec: list[int] | tuple[int, ...]) -> np.ndarray | None:
        if len(spec) != 4:
            return None
        x, y, w, h = (int(v) for v in spec)
        if w <= 0 or h <= 0:
            return None
        fh, fw = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(fw, x + w), min(fh, y + h)
        if x1 <= x0 or y1 <= y0:
            return None
        return frame[y0:y1, x0:x1]

    def _crop_teampreview_slot(
        self,
        frame: np.ndarray,
        group_key: str,
        slot_index: int,
    ) -> np.ndarray | None:
        group = self.teampreview_regions.get(group_key, {})
        if not isinstance(group, dict):
            return None
        spec = group.get(f"slot_{slot_index}")
        if not spec:
            return None
        return self._crop_box(frame, spec)

    @staticmethod
    def _map_ocr_to_species_id(text: str) -> str:
        cleaned = _clean_species_text(text)
        if not cleaned:
            return "unknown"
        try:
            return to_id_str(cleaned)
        except Exception:
            return "unknown"

    def _identify_sprite_crop(
        self,
        crop: np.ndarray | None,
        *,
        exclude_forms: bool = False,
        allowed: set[str] | None = None,
    ) -> str:
        if crop is None or crop.size == 0:
            return "unknown"
        try:
            if not self.sprite_matcher.ready:
                self.sprite_matcher.build_index()
            return self.sprite_matcher.identify_sprite(
                crop, exclude_forms=exclude_forms, allowed=allowed
            )
        except (FileNotFoundError, RuntimeError):
            return "unknown"

    def _fuzzy_own_species(self, text: str) -> str | None:
        """Snap a noisy nameplate OCR string to one of our known 6 species.

        Tolerates OCR garble ("Garchompl" -> "garchomp") via difflib ratio over
        the closed set. Returns ``None`` when nothing is close enough.
        """
        if not text or not self.own_team_species:
            return None
        norm = re.sub(r"[^a-z0-9]", "", text.lower())
        if not norm:
            return None
        best: str | None = None
        best_score = 0.0
        for species in self.own_team_species:
            score = difflib.SequenceMatcher(None, norm, species).ratio()
            # Substring containment is a strong signal for run-on OCR lines that
            # merge two nameplates (e.g. "staraptorandgarchomp").
            if species in norm:
                score = max(score, 0.9)
            if score > best_score:
                best_score, best = score, species
        return best if best_score >= 0.6 else None

    def _read_nameplate_species(self, frame: np.ndarray, name_key: str | None) -> str | None:
        """OCR a player nameplate region and fuzzy-match it to our closed set."""
        if not name_key:
            return None
        crop = self._crop_region(frame, name_key)
        if crop is None or crop.size == 0:
            return None
        raw = self._ocr_crop(crop)
        return self._fuzzy_own_species(raw)

    def parse_team_preview(self, frame: np.ndarray) -> dict[str, list[str]]:
        """Parse ally and enemy teams from team-preview sprites (OCR fallback for ally)."""
        ally_team: list[str] = []
        enemy_team: list[str] = []

        for slot in range(1, 7):
            # Team preview shows base forms only -- exclude Mega/Primal/Gmax candidates.
            ally_crop = self._crop_teampreview_slot(frame, "ally_sprite_slots", slot)
            if ally_crop is not None and ally_crop.size > 0:
                ally_id = self._identify_sprite_crop(ally_crop, exclude_forms=True)
            else:
                ally_crop = self._crop_teampreview_slot(frame, "ally_name_slots", slot)
                if ally_crop is not None and ally_crop.size > 0:
                    ally_text = self._ocr_crop(ally_crop)
                    ally_id = self._map_ocr_to_species_id(ally_text)
                else:
                    ally_id = "unknown"
            ally_team.append(ally_id)

            enemy_crop = self._crop_teampreview_slot(frame, "enemy_sprite_slots", slot)
            if enemy_crop is not None and enemy_crop.size > 0:
                enemy_team.append(self._identify_sprite_crop(enemy_crop, exclude_forms=True))
            else:
                enemy_team.append("unknown")

        return {"ally_team": ally_team, "enemy_team": enemy_team}

    def _name_region_from_hp(self, hp_region_key: str) -> list[int]:
        spec = self.regions.get(hp_region_key)
        if not spec or len(spec) != 4:
            return []
        x, y, w, h = (int(v) for v in spec)
        name_h = min(_NAME_REGION_EXPAND_UP, y)
        return [x, max(0, y - name_h), w, name_h + h]

    def _search_roi(self, frame: np.ndarray, template_name: str) -> np.ndarray:
        region_key = _TEMPLATE_SEARCH_REGIONS.get(template_name)
        if region_key:
            crop = self._crop_region(frame, region_key)
            if crop is not None:
                return crop
        return frame

    def match_template(
        self,
        frame: np.ndarray,
        template_name: str,
        *,
        roi: np.ndarray | None = None,
    ) -> float:
        template = self._templates.get(template_name)
        if template is None:
            return 0.0
        haystack = roi if roi is not None else self._search_roi(frame, template_name)
        if haystack.shape[0] < template.shape[0] or haystack.shape[1] < template.shape[1]:
            return 0.0
        gray = cv2.cvtColor(haystack, cv2.COLOR_BGR2GRAY) if haystack.ndim == 3 else haystack
        result = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)
        return float(max_val)

    def _detect_turn_decision(self, frame: np.ndarray, confidence_by_name: dict[str, float]) -> bool:
        if confidence_by_name.get("target_overlay_close", 0.0) >= 0.88:
            return False
        if confidence_by_name.get("move_panel_anchor", 0.0) >= 0.70:
            return False
        fight = confidence_by_name.get("fight_button", 0.0)
        pokemon = confidence_by_name.get("pokemon_button", 0.0)
        # A genuine command menu scores ~1.0 on Fight. The team-preview screen only
        # weakly resembles it (~0.45), so require a strong match to avoid firing on
        # preview / other screens that happen to show a timer.
        if max(fight, pokemon) < 0.55:
            return False
        timer = self._crop_region(frame, "decision_state_move_timer")
        if timer is None:
            return max(fight, pokemon) >= 0.55
        return float(np.mean(timer)) > 30.0

    def _detect_team_preview(self, frame: np.ndarray) -> bool:
        """OCR the centre prompt ("Select N Pokemon to send into battle").

        The teampreview_header *template* matches only dark background and never
        fires, so detection is done by reading the distinctive prompt text. This
        is robust to the singles/doubles pick count.
        """
        if not self.ocr_enabled:
            return False
        crop = self._crop_region(frame, "teampreview_prompt")
        if crop is None or crop.size == 0:
            return False
        text = (read_text_lines(crop, self._get_ocr_reader()) or "").lower()
        if not text:
            return False
        return "send into battle" in text or ("select" in text and "pok" in text)

    @staticmethod
    def _parse_intro_rank_banner(text: str) -> dict[str, Any]:
        """Parse ranked intro footer: ``{Tier name} Tier`` + ``Rank N`` (N in 1–4)."""
        raw = (text or "").strip()
        tier: str | None = None
        rank: int | None = None
        tier_m = re.search(r"([\w\s]+Tier)", raw, flags=re.IGNORECASE)
        if tier_m:
            tier = tier_m.group(1).strip()
        rank_m = re.search(r"Rank\s*(\d+)", raw, flags=re.IGNORECASE)
        if rank_m:
            n = int(rank_m.group(1))
            if 1 <= n <= 4:
                rank = n
        return {"tier": tier, "rank": rank, "raw_ocr": raw}

    @staticmethod
    def parse_battle_outcome(text: str | None) -> dict[str, Any] | None:
        """Parse post-battle banner text (``You defeated …`` / ``You lost to …``)."""
        raw = (text or "").strip()
        if not raw:
            return None
        win_m = re.search(r"you\s+defeat\w*", raw, flags=re.IGNORECASE)
        if win_m:
            tail = raw[win_m.end() :].strip().rstrip("!. ")
            return {"outcome": "win", "message": raw, "opponent": tail or None}
        loss_m = re.search(r"you\s+(?:lost|lose)(?:\s+to)?", raw, flags=re.IGNORECASE)
        if loss_m:
            tail = raw[loss_m.end() :].strip().rstrip("!. ")
            return {"outcome": "loss", "message": raw, "opponent": tail or None}
        return None

    def read_battle_outcome(self, frame: np.ndarray) -> dict[str, Any] | None:
        """OCR the bottom battle-log line for a win/loss banner."""
        if not self.ocr_enabled:
            return None
        crop = self._crop_region(frame, "battle_action_log")
        if crop is None or crop.size == 0:
            return None
        text = self._ocr_crop(crop)
        parsed = self.parse_battle_outcome(text)
        if parsed is not None:
            parsed["source"] = "battle_action_log"
        return parsed

    def _detect_battle_intro(self, frame: np.ndarray) -> bool:
        """Ranked/casual VS splash between team preview and the first turn."""
        if not self.ocr_enabled:
            return False
        header_crop = self._crop_region(frame, "intro_mode_header")
        if header_crop is None or header_crop.size == 0:
            return False
        header = self._ocr_crop(header_crop).lower()
        if not header:
            return False
        if "ranked" not in header and "battle" not in header:
            return False
        player_crop = self._crop_region(frame, "intro_player_banner")
        opponent_crop = self._crop_region(frame, "intro_opponent_banner")
        player = self._ocr_crop(player_crop) if player_crop is not None else ""
        opponent = self._ocr_crop(opponent_crop) if opponent_crop is not None else ""
        combined = f"{player} {opponent}".lower()
        return "tier" in combined or "rank" in combined

    def read_battle_intro(self, frame: np.ndarray) -> dict[str, Any]:
        """OCR ranked VS splash metadata: mode, format, and per-side tier/rank."""
        header = ""
        header_crop = self._crop_region(frame, "intro_mode_header")
        if header_crop is not None and header_crop.size > 0:
            header = self._ocr_crop(header_crop)
        player_raw = ""
        opponent_raw = ""
        player_crop = self._crop_region(frame, "intro_player_banner")
        opponent_crop = self._crop_region(frame, "intro_opponent_banner")
        if player_crop is not None and player_crop.size > 0:
            player_raw = self._ocr_crop(player_crop)
        if opponent_crop is not None and opponent_crop.size > 0:
            opponent_raw = self._ocr_crop(opponent_crop)
        header_l = header.lower()
        battle_mode = "ranked" if "ranked" in header_l else "unknown"
        if "double battle" in header_l:
            format_hint = "doubles"
        elif "single battle" in header_l:
            format_hint = "singles"
        else:
            format_hint = "unknown"
        return {
            "mode_header": header,
            "battle_mode": battle_mode,
            "format_hint": format_hint,
            "player": self._parse_intro_rank_banner(player_raw),
            "opponent": self._parse_intro_rank_banner(opponent_raw),
        }

    def _detect_move_selection(self, frame: np.ndarray) -> bool:
        """OCR the "Move Info" button, which appears only on the move list.

        The move_panel_anchor template is too weak (~0.5) on this screen, so it
        would otherwise fall through to ANIMATION and the loop could never act on
        (or recover from) an open move list.
        """
        if not self.ocr_enabled:
            return False
        crop = self._crop_region(frame, "move_select_marker")
        if crop is None or crop.size == 0:
            return False
        text = (read_text_lines(crop, self._get_ocr_reader()) or "").lower()
        # OCR often renders "Move Info" as "Move Into"; accept either.
        return "move" in text and ("info" in text or "into" in text)

    def _detect_force_switch(self, frame: np.ndarray) -> bool:
        """Forced replacement / in-battle party screen.

        The party screen shows the opponent's name in a saturated red "Battle
        Info" pill on the right that the command/move menus never show. We match
        that pill by *colour* (the UI background), not by OCR-ing the name -- the
        name is opponent-specific, and OCR here is slow and flaky. This is a
        sub-millisecond check, so it runs every frame. If the anchor region isn't
        configured we fall back to the old (expensive) party-HP OCR heuristic.
        """
        frac = self._force_switch_anchor_red_fraction(frame)
        if frac is not None:
            return frac >= _FORCE_SWITCH_ANCHOR_MIN_RED
        if not self.ocr_enabled:
            return False
        return len(self.read_party_slots(frame, max_slots=3)) >= 2

    def _force_switch_anchor_red_fraction(self, frame: np.ndarray) -> float | None:
        """Fraction of the anchor region filled by the red name-pill colour.

        Returns ``None`` when the ``force_switch_anchor`` region is unconfigured,
        so callers can fall back. Matching colour (not text) keeps the check
        opponent-agnostic and template-matching cheap.
        """
        crop = self._crop_region(frame, "force_switch_anchor")
        if crop is None or crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 90, 90), (12, 255, 255)) | cv2.inRange(
            hsv, (165, 90, 90), (180, 255, 255)
        )
        return float(mask.mean()) / 255.0

    def read_party_slots(self, frame: np.ndarray, *, max_slots: int = 6) -> list[dict[str, Any]]:
        """Per-slot party HP for force-switch selection (slot index is 1-based).

        Returns one entry per readable bench row with ``slot``, ``hp``,
        ``max_hp`` and ``alive``. Rows that don't OCR into a fraction are skipped.
        """
        slots: list[dict[str, Any]] = []
        if not self.ocr_enabled:
            return slots
        reader = self._get_ocr_reader()
        for slot in range(1, max(1, min(max_slots, 6)) + 1):
            crop = self._crop_region(frame, f"force_switch_hp_{slot}")
            if crop is None or crop.size == 0:
                continue
            text = read_text_lines(crop, reader) or ""
            match = _HP_FRACTION_RE.search(text)
            if not match:
                continue
            try:
                cur, mx = int(match.group(1)), int(match.group(2))
            except ValueError:
                continue
            slots.append(
                {"slot": slot, "hp": cur, "max_hp": mx, "alive": cur > 0, "hp_text": f"{cur}/{mx}"}
            )
        return slots

    def read_party_species(self, frame: np.ndarray, *, max_slots: int = 6) -> dict[int, str]:
        """Recognise the mon in each party-screen row by its sprite (1-based row).

        The in-battle party / force-switch list reorders as mons switch in, so the
        on-screen row order is NOT the static brought order. Reading the per-row
        sprite icon each time the window is open gives the true row->species map,
        which callers use to pick a legal (benched, non-active) replacement and to
        map a voluntary switch target to its current row. Constrained to our closed
        team set; Mega forms are canonicalised back to the roster base. Returns only
        rows whose ``force_switch_sprite_N`` region is configured and recognised.
        """
        out: dict[int, str] = {}
        allowed = self._own_team_keys or None
        for slot in range(1, max(1, min(max_slots, 6)) + 1):
            crop = self._crop_region(frame, f"force_switch_sprite_{slot}")
            if crop is None or crop.size == 0:
                continue
            species = self._identify_sprite_crop(
                crop, exclude_forms=allowed is None, allowed=allowed
            )
            if not species or species == "unknown":
                continue
            out[slot] = self._canon_species(species, self._own_mega_to_base)
        return out

    def _detect_loading(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        mean_brightness = float(np.mean(gray))
        if mean_brightness < 12.0:
            return True
        indicator = self._crop_region(frame, "loading_indicator")
        if indicator is not None and float(np.mean(indicator)) < 20.0:
            return True
        return False

    def _infer_battle_format(self, ocr: dict[str, Any]) -> BattleFormatHint:
        has_b = bool(
            ocr.get("player_slot_b", {}).get("species_id")
            or ocr.get("player_slot_b", {}).get("name")
            or ocr.get("player_slot_b", {}).get("hp_text")
        )
        has_ob = bool(
            ocr.get("opp_slot_b", {}).get("species_id")
            or ocr.get("opp_slot_b", {}).get("name")
            or ocr.get("opp_slot_b", {}).get("hp_text")
        )
        if has_b or has_ob:
            return "doubles"
        has_a = bool(
            ocr.get("player_slot_a", {}).get("species_id")
            or ocr.get("player_slot_a", {}).get("name")
            or ocr.get("player_slot_a", {}).get("hp_text")
        )
        if has_a:
            return "singles"
        return "unknown"

    def get_current_state(self, frame: np.ndarray) -> GameState:
        return self.perceive(frame).state

    def perceive(self, frame: np.ndarray) -> PerceptionResult:
        matches: list[TemplateMatch] = []
        confidence_by_name: dict[str, float] = {}

        for name in _STATE_CHECK_ORDER:
            confidence = self.match_template(frame, name)
            state = _TEMPLATE_STATE_MAP.get(name, "UNKNOWN")
            matches.append(TemplateMatch(name=name, confidence=confidence, state=state))
            confidence_by_name[name] = confidence

            if confidence >= self.confidence_threshold:
                if (
                    name == "target_overlay_close"
                    and confidence < 0.88
                    and confidence_by_name.get("move_panel_anchor", 0.0) < 0.70
                ):
                    continue
                resolved_state = state
                for group_state, members in _COMPOSITE_STATE_GROUPS.items():
                    if name in members:
                        resolved_state = group_state
                        break
                ocr = (
                    self.extract_battle_data(frame)
                    if self._should_ocr_for_state(resolved_state)
                    else {}
                )
                return PerceptionResult(
                    state=resolved_state,
                    state_confidence=confidence,
                    battle_format=self._infer_battle_format(ocr),
                    template_match=name,
                    ocr=ocr,
                    raw_matches=matches,
                )

        for group_state, members in _COMPOSITE_STATE_GROUPS.items():
            best_member = max(members, key=lambda n: confidence_by_name.get(n, 0.0))
            best_conf = confidence_by_name.get(best_member, 0.0)
            if best_conf >= self.confidence_threshold:
                ocr = (
                    self.extract_battle_data(frame)
                    if self._should_ocr_for_state(group_state)
                    else {}
                )
                return PerceptionResult(
                    state=group_state,
                    state_confidence=best_conf,
                    battle_format=self._infer_battle_format(ocr),
                    template_match=best_member,
                    ocr=ocr,
                    raw_matches=matches,
                )

        # Team preview before the turn-decision heuristic: the preview screen has a
        # timer and weakly matches the Fight button, so it would otherwise be
        # misread as TURN_DECISION.
        if self._detect_team_preview(frame):
            counter = self._read_preview_counter(frame)
            ocr = {"teampreview": counter} if counter else {}
            return PerceptionResult(
                state="TEAM_PREVIEW",
                state_confidence=0.99,
                battle_format="unknown",
                template_match="teampreview_ocr",
                ocr=ocr,
                raw_matches=matches,
            )

        if self._detect_battle_intro(frame):
            intro = self.read_battle_intro(frame)
            return PerceptionResult(
                state="BATTLE_INTRO",
                state_confidence=0.98,
                battle_format=str(intro.get("format_hint") or "unknown"),
                template_match="battle_intro_ocr",
                ocr={"battle_intro": intro},
                raw_matches=matches,
            )

        # Move list (Fight already tapped). Detect before the turn heuristic so a
        # lingering move list isn't mislabeled ANIMATION.
        if self._detect_move_selection(frame):
            ocr = self.extract_battle_data(frame)
            return PerceptionResult(
                state="MOVE_SELECTION",
                state_confidence=0.95,
                battle_format=self._infer_battle_format(ocr),
                template_match="move_select_ocr",
                ocr=ocr,
                raw_matches=matches,
            )

        # Forced replacement after a faint: the party list is open. Detect before
        # the turn heuristic so it isn't mislabeled ANIMATION (which left the bot
        # stuck, unable to pick a replacement).
        if self._detect_force_switch(frame):
            return PerceptionResult(
                state="FORCE_SWITCH",
                state_confidence=0.97,
                battle_format="unknown",
                template_match="force_switch_ocr",
                raw_matches=matches,
            )

        if self._detect_turn_decision(frame, confidence_by_name):
            ocr = self.extract_battle_data(frame)
            best_member = max(
                _COMPOSITE_STATE_GROUPS["TURN_DECISION"],
                key=lambda n: confidence_by_name.get(n, 0.0),
            )
            return PerceptionResult(
                state="TURN_DECISION",
                state_confidence=confidence_by_name.get(best_member, 0.0),
                battle_format=self._infer_battle_format(ocr),
                template_match=f"{best_member}_heuristic",
                ocr=ocr,
                raw_matches=matches,
            )

        best = max(matches, key=lambda m: m.confidence) if matches else None

        if self._detect_loading(frame):
            return PerceptionResult(
                state="LOADING",
                state_confidence=1.0,
                battle_format="unknown",
                template_match="brightness",
                raw_matches=matches,
            )

        ocr = self.extract_battle_data(frame)
        battle_format = self._infer_battle_format(ocr)
        if ocr and any(slot.get("hp_text") for slot in ocr.values() if isinstance(slot, dict)):
            return PerceptionResult(
                state="ANIMATION",
                state_confidence=0.5,
                battle_format=battle_format,
                template_match="hp_presence",
                ocr=ocr,
                raw_matches=matches,
            )

        return PerceptionResult(
            state="UNKNOWN",
            state_confidence=best.confidence if best else 0.0,
            battle_format=battle_format,
            template_match=best.name if best else "",
            ocr=ocr,
            raw_matches=matches,
        )

    @staticmethod
    def _should_ocr_for_state(state: GameState) -> bool:
        return state in {
            "TURN_DECISION",
            "MOVE_SELECTION",
            "TARGET_SELECTION",
            "ANIMATION",
            "TEAM_PREVIEW",
        }

    def preprocess_for_ocr(self, crop: np.ndarray) -> np.ndarray:
        """Grayscale + light blur; avoids color-background bias before OCR."""
        if crop.ndim == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop.copy()
        scale = 2 if max(gray.shape[:2]) < 120 else 1
        if scale > 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        return gray

    def read_battle_log(self, frame: np.ndarray) -> str | None:
        """OCR the bottom battle-log text box (move/stat/faint/weather messages).

        Returns the recognized text, or ``None`` when OCR is disabled or the box
        is empty. Uses luminance thresholding to isolate UI text before EasyOCR.

        Single-frame only: the loop samples at ~0.5–2 Hz (OCR + decisions), so a
        temporal median over recent crops dilutes brief lines (e.g. Meteor Beam
        on one frame, blank/effects on neighbors) into an empty OCR result.
        """
        if not self.ocr_enabled:
            return None
        crop = self._crop_region(frame, "battle_action_log")
        if crop is None or crop.size == 0:
            return None
        self._log_frame_buffer.push_if_text(crop)
        buffer_frames = self._log_frame_buffer.frames()
        text = ""
        if buffer_frames:
            text = read_battle_log_lines(
                buffer_frames,
                self._get_ocr_reader(),
                min_conf=_LOG_MIN_CONF,
            )
        if not text:
            text = read_text_lines(
                crop,
                self._get_ocr_reader(),
                min_conf=_LOG_MIN_CONF,
            )
        return text.strip() or None

    def read_ability_item_popups(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """OCR the left/right mid-screen ability & item activation banners.

        Returns dicts ``{"text", "banner_side", "is_opponent", "key"}``. In
        doubles the left banner is our mon; the right banner is the opponent's.
        """
        if not self.ocr_enabled:
            return []
        from src.cv_bridge.ocr_utils import read_popup_banner_lines

        reader = self._get_ocr_reader()
        readings: list[dict[str, Any]] = []
        for side, key in (("left", "ability_item_popup_left"), ("right", "ability_item_popup_right")):
            crop = self._crop_region(frame, key)
            if crop is None or crop.size == 0:
                continue
            text = read_popup_banner_lines(crop, reader, min_conf=_POPUP_MIN_CONF)
            if not text:
                continue
            is_opponent = side == "right"
            readings.append(
                {
                    "text": text,
                    "banner_side": side,
                    "is_opponent": is_opponent,
                    "key": f"{side}:{text}",
                }
            )
        return readings

    def _ocr_crop(self, crop: np.ndarray) -> str:
        if not self.ocr_enabled or crop.size == 0:
            return ""
        gray = self.preprocess_for_ocr(crop)
        reader = self._get_ocr_reader()
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        lines = reader.readtext(rgb, detail=0, paragraph=True)
        return " ".join(str(line) for line in lines).strip()

    def _read_ally_hp(self, hp_crop: np.ndarray | None, known_max: int | None) -> dict[str, Any]:
        """Ally slots show ``current/max`` numerals; parse the exact fraction."""
        empty = {
            "hp": None,
            "max_hp": None,
            "hp_percent": None,
            "hp_text": "",
            "hp_bar_present": False,
        }
        if hp_crop is None or hp_crop.size == 0 or not self.ocr_enabled:
            return empty
        parsed = parse_hp_text(
            hp_crop, self._get_ocr_reader(), known_max=known_max, min_conf=_HP_MIN_CONF
        )
        if parsed is None:
            return empty
        cur, mx = parsed
        pct = (100.0 * cur / mx) if mx > 0 else None
        return {
            "hp": cur,
            "max_hp": mx,
            "hp_percent": pct,
            "hp_text": f"{cur}/{mx}",
            "hp_bar_present": True,
        }

    def _read_enemy_hp(self, hp_crop: np.ndarray | None) -> dict[str, Any]:
        """Enemy slots show a ``NN%`` readout; fall back to bar colour masking."""
        empty = {
            "hp": None,
            "max_hp": None,
            "hp_percent": None,
            "hp_text": "",
            "hp_bar_present": False,
        }
        if hp_crop is None or hp_crop.size == 0:
            return empty
        pct = (
            parse_hp_percent(hp_crop, self._get_ocr_reader(), min_conf=_HP_MIN_CONF)
            if self.ocr_enabled
            else None
        )
        if pct is not None:
            return {
                "hp": None,
                "max_hp": None,
                "hp_percent": pct,
                "hp_text": f"{int(pct)}%",
                "hp_bar_present": True,
            }
        # Colour-mask fallback only when a real bar is present; empty slots have no
        # green/yellow/red chrome and must report hp_bar_present=False.
        if not hp_bar_present(hp_crop):
            return empty
        bar_pct = get_hp_percentage_from_bar(hp_crop) * 100.0
        return {
            "hp": None,
            "max_hp": None,
            "hp_percent": bar_pct,
            "hp_text": f"~{int(round(bar_pct))}%",
            "hp_bar_present": True,
        }

    def _extract_slot(
        self,
        frame: np.ndarray,
        hp_key: str,
        sprite_key: str,
        *,
        is_enemy: bool = False,
        known_max: int | None = None,
        name_key: str | None = None,
    ) -> dict[str, Any]:
        hp_crop = self._crop_region(frame, hp_key)
        sprite_crop = self._crop_region(frame, sprite_key)

        if is_enemy:
            hp = self._read_enemy_hp(hp_crop)
        else:
            hp = self._read_ally_hp(hp_crop, known_max)

        # Identify the on-field mon by its icon. With a known closed set (our 6, or
        # the enemy's team-preview set) we restrict candidates to that set *and its
        # Mega/Primal forms* (exclude_forms off), then canonicalize a recognized
        # mega back to its roster base. Without a closed set we stay full-dex with
        # battle-only forms excluded (the prior behavior). The nameplate is only a
        # fallback hint for our side because trainers can nickname their mons.
        name: str | None = None
        if is_enemy:
            allowed = self._enemy_team_keys or None
            mega_to_base = self._enemy_mega_to_base
        else:
            allowed = self._own_team_keys or None
            mega_to_base = self._own_mega_to_base
            name = self._read_nameplate_species(frame, name_key)
        species_id = self._identify_sprite_crop(
            sprite_crop, exclude_forms=allowed is None, allowed=allowed
        )
        species_id = self._canon_species(species_id, mega_to_base)

        return {
            "species_id": species_id,
            "name": name,
            "hp_text": hp["hp_text"],
            "hp": hp["hp"],
            "max_hp": hp["max_hp"],
            "hp_percent": hp["hp_percent"],
            "hp_bar_present": bool(hp.get("hp_bar_present", False)),
        }

    def extract_battle_data(self, frame: np.ndarray) -> dict[str, Any]:
        """Read active battle slots: species via sprite match, HP via OCR."""
        data: dict[str, Any] = {
            "player_slot_a": self._extract_slot(
                frame,
                "player_active_hp_slot_a",
                "player_active_sprite_slot_a",
                name_key="player_active_name_slot_a",
            ),
            "player_slot_b": self._extract_slot(
                frame,
                "player_active_hp_slot_b",
                "player_active_sprite_slot_b",
                name_key="player_active_name_slot_b",
            ),
            "opp_slot_a": self._extract_slot(
                frame, "opp_active_hp_slot_a", "opp_active_sprite_slot_a", is_enemy=True
            ),
            "opp_slot_b": self._extract_slot(
                frame, "opp_active_hp_slot_b", "opp_active_sprite_slot_b", is_enemy=True
            ),
        }

        # NOTE: the team-preview counter and the move timer are intentionally NOT
        # OCR'd here. extract_battle_data runs every battle frame, and neither is
        # needed in-battle: the counter only matters on the preview screen (read in
        # the TEAM_PREVIEW path via _read_preview_counter) and the timer value was
        # never consumed. State detection uses a cheap brightness check on the
        # timer region instead. This keeps the hot loop OCR-light.

        return data

    # During post-hit animations the targeted ally slot(s) show the same bottom-HUD
    # icon as on the command menu; empty slots stay dark (see player_active_sprite_*).
    _ALLY_HUD_SPRITE_STD_MIN = 40.0
    _ALLY_HUD_SPRITE_MEAN_MIN = 50.0

    def read_ally_move_target_slots(self, frame: np.ndarray) -> list[str]:
        """Return ally slot suffixes ('a'/'b') whose HUD icon is visible (move targets).

        After an opponent attack, Champions highlights the targeted mon(s) in the
        bottom ally HUD using the same sprite regions as the command menu.
        """
        targets: list[str] = []
        for suffix, sprite_key in (
            ("a", "player_active_sprite_slot_a"),
            ("b", "player_active_sprite_slot_b"),
        ):
            crop = self._crop_region(frame, sprite_key)
            if crop is None or crop.size == 0:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            std = float(np.std(gray))
            mean = float(np.mean(gray))
            if std >= self._ALLY_HUD_SPRITE_STD_MIN and mean >= self._ALLY_HUD_SPRITE_MEAN_MIN:
                targets.append(suffix)
        return targets

    def _read_preview_counter(self, frame: np.ndarray) -> dict[str, Any] | None:
        """OCR the team-preview ``N/M`` selection counter (preview screen only)."""
        if not self.ocr_enabled:
            return None
        crop = self._crop_region(frame, "teampreview_selection_counter")
        if crop is None or crop.size == 0:
            return None
        text = self._ocr_crop(crop)
        m = re.search(r"(\d+)\s*/\s*(\d+)", text)
        if not m:
            return None
        return {"selected": int(m.group(1)), "required": int(m.group(2)), "text": text}
