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

from config.regulation import REGULATION
from src.cv_bridge.action_executor import load_ui_coordinates
from src.cv_bridge.battle_event_pipeline import BattleTextObservation
from src.cv_bridge.log_ocr_preprocess import LogFrameBuffer
from src.cv_bridge.ocr_utils import (
    get_hp_bar_right_edge,
    get_hp_percentage_from_bar,
    hp_bar_present,
    parse_hp_percent,
    parse_hp_text,
    read_battle_log_candidate,
    read_text_candidate,
    read_text_lines,
)
from src.cv_bridge.sprite_matcher import SpriteMatcher, _is_battle_only_form, _norm_species, mega_forms_in_vocab
from src.cv_bridge.type_icons import TypeIconReader, species_types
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
# ``target_overlay_close`` is a small, low-texture navy crop. Battle animations
# can resemble it surprisingly closely (0.88-0.92 in the 2026-08-23 run), so it
# needs a stricter threshold than the other state templates. The actual static
# overlay anchor is an almost exact match.
_TARGET_OVERLAY_MIN_CONF = 0.95
# Template-only state detection accepts matches at the module-wide threshold
# (normally 0.70). The fallback heuristic exists for slightly degraded command
# menus, but must stay above animation false positives: the 2026-08-25 faint and
# Communicating frames scored 0.553-0.607 against the absent Pokemon button,
# while retained real command menus score 1.0 against Fight.
_TURN_DECISION_HEURISTIC_MIN_CONF = 0.65
# The currently commanded ally has a bright lime outline around its lower HUD
# card. Retained command screens measure roughly 0.10-0.15 lime coverage for the
# active card and <0.01 for its partner, leaving a broad threshold/margin.
_COMMAND_HIGHLIGHT_MIN_FRACTION = 0.04
_COMMAND_HIGHLIGHT_MIN_MARGIN = 0.02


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
    "RANK_UP_REWARD",
    "TITLE_SCREEN",
    "BATTLE_INTRO",
]

_HP_FRACTION_RE = re.compile(r"(\d{1,3})\s*[/I|]\s*(\d{1,3})")

BattleFormatHint = Literal["singles", "doubles", "unknown"]

_DEFAULT_TEMPLATES = Path(__file__).resolve().parent / "templates"
_DEX_PATH = Path(__file__).resolve().parents[2] / "data" / REGULATION.slug / "showdown_dex_fa76963.json"
_MENU_ANCHOR = Path(__file__).resolve().parent / "assets" / "menu_anchors" / "battle_info.png"
# The X "Battle Info" pill shows on every command menu and target overlay and on no battle animation:
# real menus 0.96-1.00 (incl. 7 benchmark frames caught only by the weak heuristic), animation /
# "Communicating" frames that passed the weak heuristic <= 0.31 (Dec 8 B1 in rain: 11 phantom turns).
_MENU_ANCHOR_MIN_CONF = 0.6

# Search ROI keys in ui_coordinates shared.perception_regions (optional speedup).
_TEMPLATE_SEARCH_REGIONS: dict[str, str | None] = {
    "fight_button": "command_menu_fight_button",
    "fight_button_switch": "command_menu_fight_button",
    "pokemon_button": "command_menu_pokemon_button",
    "pokemon_button_switch": "command_menu_pokemon_button",
    "move_panel_anchor": "move_panel",
    "move_info_switch": "move_select_marker",
    "target_overlay_close": "target_overlay_panel",
    "target_overlay_close_switch": "target_overlay_close_switch_roi",
    "teampreview_header": "teampreview_header",
    "teampreview_done_switch": "teampreview_done_switch_roi",
    "party_battle_info_switch": "party_battle_info_switch_roi",
    "results_continue": "results_bottom_buttons",
    "results_continue_switch": "results_bottom_buttons",
    "lobby_battle": None,
    "communicating_banner": "communicating_banner",
}

_TEMPLATE_STATE_MAP: dict[str, GameState] = {
    "target_overlay_close": "TARGET_SELECTION",
    "target_overlay_close_switch": "TARGET_SELECTION",
    "move_panel_anchor": "MOVE_SELECTION",
    "move_info_switch": "MOVE_SELECTION",
    "fight_button": "TURN_DECISION",
    "fight_button_switch": "TURN_DECISION",
    "pokemon_button": "TURN_DECISION",
    "pokemon_button_switch": "TURN_DECISION",
    "teampreview_header": "TEAM_PREVIEW",
    "teampreview_done_switch": "TEAM_PREVIEW",
    "party_battle_info_switch": "FORCE_SWITCH",
    "results_continue": "RESULTS",
    "results_continue_switch": "RESULTS",
    "lobby_battle": "IDLE",
    "communicating_banner": "COMMUNICATING",
}

_STATE_CHECK_ORDER: tuple[str, ...] = (
    "communicating_banner",
    "target_overlay_close",
    "target_overlay_close_switch",
    "teampreview_header",
    "teampreview_done_switch",
    "party_battle_info_switch",
    "move_panel_anchor",
    "move_info_switch",
    "fight_button",
    "fight_button_switch",
    "pokemon_button",
    "pokemon_button_switch",
    "results_continue",
    "results_continue_switch",
    "lobby_battle",
)

# Composite states: any template in group may trigger (e.g. Fight OR Pokemon menu).
_COMPOSITE_STATE_GROUPS: dict[GameState, tuple[str, ...]] = {
    "TURN_DECISION": (
        "fight_button",
        "fight_button_switch",
        "pokemon_button",
        "pokemon_button_switch",
    ),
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

    # Champions uses two horizontal layouts while the operator is choosing a
    # Bring-4.  Before the final confirmation the cards occupy the left roster
    # column; after a selection they move to the compact ``Standing By`` column
    # near the existing tap anchors.  Keep both layouts here rather than trying
    # to infer a layout from a single frame (the client can transition between
    # them immediately after the fourth selection).
    _PREVIEW_BADGE_LAYOUTS: tuple[tuple[str, int, int, int, int], ...] = (
        # name, x offset from roster tap anchor, y offset, width, height
        ("standing_by", 28, -52, 92, 104),
        ("pre_confirm", -190, -52, 65, 104),
    )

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

    def _identify_sprite_evidence(
        self,
        crop: np.ndarray | None,
        *,
        exclude_forms: bool = False,
        allowed: set[str] | None = None,
        top_n: int = 3,
    ) -> dict[str, Any]:
        """Return the selected species plus ranked confidence evidence.

        CNN ranks expose probabilities; the pHash fallback exposes distances.
        ``confidence`` is therefore a documented proxy for pHash (``1-distance``),
        not a claim that the two backends are perfectly calibrated.
        """

        empty = {
            "species_id": "unknown",
            "species_confidence": 0.0,
            "species_confidence_kind": "unavailable",
            "species_margin": None,
            "species_candidates": [],
        }
        if crop is None or crop.size == 0:
            return empty
        try:
            if not self.sprite_matcher.ready:
                self.sprite_matcher.build_index()
            species_id = self.sprite_matcher.identify_sprite(
                crop,
                exclude_forms=exclude_forms,
                allowed=allowed,
            )
            if not hasattr(self.sprite_matcher, "rank_sprite"):
                return {
                    **empty,
                    "species_id": species_id,
                    "species_confidence": 1.0 if species_id != "unknown" else 0.0,
                    "species_confidence_kind": "identity_only",
                }
            ranked = self.sprite_matcher.rank_sprite(
                crop,
                top_n=int(top_n),
                exclude_forms=exclude_forms,
                allowed=allowed,
            )
        except (FileNotFoundError, RuntimeError, AttributeError, ValueError):
            return empty
        raw_candidates = list(ranked.get("ranked") or [])
        probability_mode = ranked.get("best_prob") is not None
        confidence_kind = "cnn_probability" if probability_mode else "phash_1_minus_distance"
        candidates: list[dict[str, Any]] = []
        for raw_species, raw_value in raw_candidates:
            value = float(raw_value)
            confidence = value if probability_mode else 1.0 - value
            candidates.append(
                {
                    "species_id": str(raw_species),
                    "confidence": max(0.0, min(1.0, confidence)),
                    "raw_score": value,
                    "score_kind": "probability" if probability_mode else "distance",
                }
            )
        chosen = next(
            (
                float(row["confidence"])
                for row in candidates
                if to_id_str(str(row["species_id"])) == to_id_str(species_id)
            ),
            0.0,
        )
        return {
            "species_id": species_id,
            "species_confidence": chosen if species_id != "unknown" else 0.0,
            "species_confidence_kind": confidence_kind,
            "species_margin": ranked.get("margin"),
            "species_candidates": candidates,
        }

    @staticmethod
    def _fuzzy_species_in_set(text: str, candidates: list[str]) -> str | None:
        if not text or not candidates:
            return None
        norm = re.sub(r"[^a-z0-9]", "", text.lower())
        if not norm:
            return None
        best: str | None = None
        best_score = 0.0
        for species in candidates:
            score = difflib.SequenceMatcher(None, norm, species).ratio()
            # Substring containment is a strong signal for run-on OCR lines that
            # merge two nameplates (e.g. "staraptorandgarchomp").
            if species in norm:
                score = max(score, 0.9)
            if score > best_score:
                best_score, best = score, species
        return best if best_score >= 0.6 else None

    def _fuzzy_own_species(self, text: str) -> str | None:
        """Snap a noisy nameplate OCR string to one of our known 6 species.

        Tolerates OCR garble ("Garchompl" -> "garchomp") via difflib ratio over
        the closed set. Returns ``None`` when nothing is close enough.
        """
        return self._fuzzy_species_in_set(text, self.own_team_species)

    def _read_nameplate_species(
        self, frame: np.ndarray, name_key: str | None, *, is_enemy: bool = False
    ) -> str | None:
        """OCR a nameplate region and fuzzy-match it to our/enemy closed set.

        The raw OCR text is kept in ``self._last_nameplate_raw``: an opponent plate shows the
        nickname ("Mothra" over a Volcarona icon), which the state machine maps to the species.
        """
        self._last_nameplate_raw = None
        if not name_key:
            return None
        crop = self._crop_region(frame, name_key)
        if crop is None or crop.size == 0:
            return None
        raw = self._ocr_crop(crop)
        if not raw:
            return None
        self._last_nameplate_raw = raw
        if is_enemy:
            if self.enemy_team_species:
                matched = self._fuzzy_species_in_set(raw, self.enemy_team_species)
                if matched:
                    return matched
            mapped = self._map_ocr_to_species_id(raw)
            if mapped != "unknown":
                try:
                    vocab = (
                        self.sprite_matcher.known_species_ids()
                        if hasattr(self, "sprite_matcher")
                        and hasattr(self.sprite_matcher, "known_species_ids")
                        else set()
                    )
                except Exception:
                    vocab = set()
                if not vocab or mapped in vocab:
                    return mapped
            return None
        return self._fuzzy_own_species(raw)

    def _preview_type_reader(self) -> TypeIconReader | None:
        reader = getattr(self, "_type_icon_reader", None)
        if reader is None:
            try:
                reader = TypeIconReader()
            except Exception:  # missing assets must not break preview parsing
                reader = False
            self._type_icon_reader = reader
        return reader or None

    def _species_with_types(self, types: list[str]) -> set[str]:
        """Sprite-vocabulary species (no battle-only forms) whose dex types equal ``types`` in order."""
        cache = getattr(self, "_types_to_species", None)
        if cache is None:
            cache = {}
            try:
                dex_types = species_types(str(_DEX_PATH))
                for sid in self.sprite_matcher.known_species_ids():
                    if not _is_battle_only_form(sid) and sid in dex_types:
                        cache.setdefault(dex_types[sid], set()).add(sid)
            except (OSError, ValueError, KeyError):
                cache = {}
            self._types_to_species = cache
        return set(cache.get(tuple(types), set()))

    def _identify_preview_enemy(self, crop: np.ndarray | None, types: list[str] | None) -> str:
        """Sprite read constrained by the row's type icons (shiny / animated sprites misread otherwise)."""
        open_id = self._identify_sprite_crop(crop, exclude_forms=True)
        if not types:
            return open_id
        allowed = self._species_with_types(types)
        if not allowed or _norm_species(open_id) in allowed:
            return open_id
        if len(allowed) == 1:
            return next(iter(allowed))
        try:
            ranked = self.sprite_matcher.rank_sprite(crop, top_n=1, exclude_forms=True, allowed=allowed)
        except (FileNotFoundError, RuntimeError):
            return open_id
        return ranked.get("best_species_id") or "unknown"

    def parse_team_preview(self, frame: np.ndarray) -> dict[str, list[Any]]:
        """Parse ally and enemy teams from team-preview sprites (OCR fallback for ally).

        Enemy sprites are constrained by the type icons beside them; ``enemy_types`` holds the read
        types per row (None when unreadable, which leaves the plain sprite read).
        """
        ally_team: list[str] = []
        enemy_team: list[str] = []
        enemy_types: list[list[str] | None] = []
        type_reader = self._preview_type_reader() if frame.shape[:2] == (1080, 1920) else None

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
            types = type_reader.read_row(frame, slot - 1)["types"] if type_reader is not None else None
            enemy_types.append(types)
            if enemy_crop is not None and enemy_crop.size > 0:
                enemy_team.append(self._identify_preview_enemy(enemy_crop, types))
            else:
                enemy_team.append("unknown")

        return {"ally_team": ally_team, "enemy_team": enemy_team, "enemy_types": enemy_types}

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

    def _menu_anchor_confidence(self, frame: np.ndarray) -> float | None:
        """Best match of the command menu's "Battle Info" pill in its region; None without the asset."""
        anchor = getattr(self, "_menu_anchor_tpl", None)
        if anchor is None:
            img = cv2.imread(str(_MENU_ANCHOR), cv2.IMREAD_GRAYSCALE)
            anchor = img if img is not None and img.size else False
            self._menu_anchor_tpl = anchor
        if anchor is False:
            return None
        roi = self._crop_region(frame, "command_menu_battle_info")
        if roi is None or roi.shape[0] < anchor.shape[0] or roi.shape[1] < anchor.shape[1]:
            return None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        return float(cv2.matchTemplate(gray, anchor, cv2.TM_CCOEFF_NORMED).max())

    def _detect_turn_decision(self, frame: np.ndarray, confidence_by_name: dict[str, float]) -> bool:
        if self._is_target_overlay_match(
            confidence_by_name.get("target_overlay_close", 0.0)
        ):
            return False
        if confidence_by_name.get("move_panel_anchor", 0.0) >= 0.70:
            return False
        fight = confidence_by_name.get("fight_button", 0.0)
        pokemon = confidence_by_name.get("pokemon_button", 0.0)
        # A genuine command menu scores ~1.0 on Fight. The team-preview screen only
        # weakly resembles it (~0.45), so require a strong match to avoid firing on
        # preview / other screens that happen to show a timer.
        if max(fight, pokemon) < _TURN_DECISION_HEURISTIC_MIN_CONF:
            return False
        timer = self._crop_region(frame, "decision_state_move_timer")
        if timer is None:
            return max(fight, pokemon) >= _TURN_DECISION_HEURISTIC_MIN_CONF
        return float(np.mean(timer)) > 30.0

    def detect_commanding_slot(self, frame: np.ndarray) -> int | None:
        """Return the doubles command slot selected by the lime HUD outline.

        Champions reuses the same Fight/Pokemon menu for slot A and slot B.  The
        distinction matters during recovery: replaying slot-A taps while the UI
        is waiting for slot B changes the submitted move.  This colour signal is
        independent of OCR and remains visible on command, move, and target UI.
        """
        fractions: list[float] = []
        for key in ("command_highlight_slot_a", "command_highlight_slot_b"):
            crop = self._crop_region(frame, key)
            if crop is None or crop.size == 0:
                return None
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            lime = cv2.inRange(hsv, (30, 150, 160), (70, 255, 255))
            fractions.append(float(lime.mean()) / 255.0)
        best = int(np.argmax(fractions))
        other = 1 - best
        if fractions[best] < _COMMAND_HIGHLIGHT_MIN_FRACTION:
            return None
        if fractions[best] - fractions[other] < _COMMAND_HIGHLIGHT_MIN_MARGIN:
            return None
        return best

    @staticmethod
    def _is_target_overlay_match(confidence: float) -> bool:
        return float(confidence) >= _TARGET_OVERLAY_MIN_CONF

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
        return self._is_team_preview_prompt(text)

    @staticmethod
    def _is_team_preview_prompt(text: str) -> bool:
        """True for OCR of "Select N Pokemon to send into battle.", tolerating misreads.

        Live OCR joins words ("Selec4 Pokemon tosend into battle:") and garbles
        letters ("Select 4 Polemon to send iito battle.", "Select 4Rokemon to sexd
        into battle:"); missing one preview frame between previews started a new
        battle on Dec 8.
        """
        text = (text or "").lower()
        if not text:
            return False
        compact = re.sub(r"\s+", "", text)
        if "sendintobattle" in compact or ("select" in text and "pok" in text):
            return True
        letters = re.sub(r"[^a-z]", "", text)
        if len(letters) < 20:
            return False
        return difflib.SequenceMatcher(None, letters, "selectpokemontosendintobattle").ratio() >= 0.8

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

    @staticmethod
    def _is_rank_up_reward_text(text: str | None) -> bool:
        """Recognize the post-win Rank-Up Reward title despite OCR punctuation."""
        normalized = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
        return bool(re.search(r"\brank\s+up\s+reward\b", normalized))

    def _detect_rank_up_reward(self, frame: np.ndarray) -> bool:
        """Detect the modal that must be closed before the results menu appears."""
        if not self.ocr_enabled:
            return False
        crop = self._crop_region(frame, "rank_up_reward_header")
        if crop is None or crop.size == 0:
            return False
        return self._is_rank_up_reward_text(self._ocr_crop(crop))

    @staticmethod
    def _is_title_screen_text(prompt: str | None, footer: str | None) -> bool:
        """Recognize the Champions boot/title screen without matching battle HUD text."""
        prompt_norm = re.sub(r"[^a-z]", "", (prompt or "").lower())
        footer_norm = re.sub(r"[^a-z0-9 ]", " ", (footer or "").lower())
        # The glow behind START consistently makes EasyOCR read its A as U on
        # the captured 1.1.5 title screen ("STURT"). The footer is required too,
        # so this narrow substitution cannot trigger on an in-battle word.
        has_start = bool(re.search(r"st[au]rt", prompt_norm))
        has_footer = "support id" in footer_norm or (
            "pokemon" in footer_norm and "nintendo" in footer_norm
        )
        return has_start and has_footer

    def _detect_title_screen(self, frame: np.ndarray) -> bool:
        """Detect a reset to the title screen before HUD OCR creates false HP bars."""
        if not self.ocr_enabled:
            return False
        prompt = self._crop_region(frame, "title_start_prompt")
        footer = self._crop_region(frame, "title_footer")
        if prompt is None or prompt.size == 0 or footer is None or footer.size == 0:
            return False
        # Check the unique footer first. Ordinary battle-animation frames fail
        # here, avoiding a second OCR call for the START prompt on the hot path.
        footer_text = self._ocr_crop(footer)
        footer_norm = re.sub(r"[^a-z0-9 ]", " ", footer_text.lower())
        if "support id" not in footer_norm and not (
            "pokemon" in footer_norm and "nintendo" in footer_norm
        ):
            return False
        return self._is_title_screen_text(self._ocr_crop(prompt), footer_text)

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

        The party screen shows the opponent's name in a saturated red pill on the
        right and our name in a saturated purple/blue pill on the top-left. Checking
        both (when configured) eliminates false positives from red stadium flames
        during faint animations while remaining sub-millisecond and opponent-agnostic.
        """
        frac = self._force_switch_anchor_red_fraction(frame)
        if frac is not None:
            if frac < _FORCE_SWITCH_ANCHOR_MIN_RED:
                return False
            banner_frac = self._force_switch_player_banner_fraction(frame)
            if banner_frac is not None and banner_frac < 0.30:
                return False
            # Red stadium flames + purple snow/crowd/post-battle mission banners can both
            # hit the colour gates (red ~0.55..0.62). When OCR is active and party HP ROIs
            # are configured, confirm at least 2 real Lv50 party HP fractions (max_hp >= 40).
            if self.ocr_enabled and "force_switch_hp_1" in self.regions:
                valid_party = [
                    s for s in self.read_party_slots(frame, max_slots=4)
                    if int(s.get("max_hp", 0)) >= 40
                ]
                if len(valid_party) < 2:
                    return False
            return True
        if not self.ocr_enabled:
            return False
        return len(self.read_party_slots(frame, max_slots=3)) >= 2

    def _force_switch_player_banner_fraction(self, frame: np.ndarray) -> float | None:
        """Fraction of the top-left player trainer pill filled with blue/purple."""
        crop = self._crop_region(frame, "force_switch_player_banner")
        if crop is None or crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (100, 65, 65), (145, 255, 255))
        return float(mask.mean()) / 255.0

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
        ``max_hp`` and ``alive``. Rows that don't OCR into a valid Lv50 fraction
        are skipped.
        """
        slots: list[dict[str, Any]] = []
        if not self.ocr_enabled:
            return slots
        reader = self._get_ocr_reader()
        for slot in range(1, max(1, min(max_slots, 6)) + 1):
            crop = self._crop_region(frame, f"force_switch_hp_{slot}")
            if crop is None or crop.size == 0:
                continue
            parsed = parse_hp_text(crop, reader, min_conf=_HP_MIN_CONF)
            if parsed is None:
                text = read_text_lines(crop, reader) or ""
                match = _HP_FRACTION_RE.search(text)
                if not match:
                    continue
                try:
                    cur, mx = int(match.group(1)), int(match.group(2))
                except ValueError:
                    continue
            else:
                cur, mx = parsed
            if mx <= 0 or mx > 450 or cur < 0 or cur > mx:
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
        # Only use the small loading_indicator box when the whole frame is actually dark
        # (Psychic Terrain / dark stadium floor animations have mean ~55-65 while the corner
        # indicator box dips to ~15, which previously hid 20s of Weak Armor / Weakness Policy logs).
        if mean_brightness < 25.0:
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
                if name == "target_overlay_close" and not self._is_target_overlay_match(
                    confidence
                ):
                    continue
                if name == "target_overlay_close_switch" and confidence < 0.92:
                    continue
                resolved_state = state
                for group_state, members in _COMPOSITE_STATE_GROUPS.items():
                    if name in members:
                        resolved_state = group_state
                        break
                if resolved_state == "TEAM_PREVIEW":
                    counter = self._read_preview_counter(frame)
                    ocr = {"teampreview": counter} if counter else {}
                else:
                    ocr = (
                        self.extract_battle_data(frame, state=resolved_state)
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
                    self.extract_battle_data(frame, state=group_state)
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

        # A rank-up reward can cover the normal results buttons after a win. Detect
        # its distinctive title before the other OCR fallbacks so the control loop
        # can close it and expose the results menu.
        if self._detect_rank_up_reward(frame):
            return PerceptionResult(
                state="RANK_UP_REWARD",
                state_confidence=0.99,
                battle_format="unknown",
                template_match="rank_up_reward_ocr",
                raw_matches=matches,
            )

        # A client/network reset can return directly to the boot title while a
        # deploy battle is active. Detect it before the generic HP-presence
        # fallback: bright title artwork otherwise produces false HUD readings.
        if self._detect_title_screen(frame):
            return PerceptionResult(
                state="TITLE_SCREEN",
                state_confidence=0.99,
                battle_format="unknown",
                template_match="title_screen_ocr",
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
            best_conf = confidence_by_name.get(best_member, 0.0)
            # Guard weak pokemon_button heuristic matches (0.65-0.75 on round stadium floor
            # lights during KO camera pans) by requiring visible ally HUD evidence.
            has_ally_hud = any(
                bool(
                    isinstance(ocr.get(sk), dict)
                    and (
                        ocr[sk].get("hp_text")
                        or ocr[sk].get("hp_bar_present")
                        or ocr[sk].get("name")
                    )
                )
                for sk in ("player_slot_a", "player_slot_b")
            )
            anchor = self._menu_anchor_confidence(frame)
            weak_ok = (anchor >= _MENU_ANCHOR_MIN_CONF) if anchor is not None else (has_ally_hud or not self.ocr_enabled)
            if best_conf >= 0.78 or weak_ok:
                return PerceptionResult(
                    state="TURN_DECISION",
                    state_confidence=best_conf,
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
        observation = self.read_battle_log_observation(frame)
        return observation.text or None

    def read_battle_log_observation(self, frame: np.ndarray) -> BattleTextObservation:
        """Read the log while preserving OCR alternatives and confidence.

        The temporal candidate remains the normal fast path.  When it is weak,
        also read the current frame through the legacy preprocessing so the event
        interpreter receives two independent hypotheses instead of one guessed
        sentence.  The raw crop is retained only for the lifetime of this
        observation, allowing an opt-in vision model fallback without writing an
        additional image file.
        """

        if not self.ocr_enabled:
            return BattleTextObservation(candidates=[])
        crop = self._crop_region(frame, "battle_action_log")
        if crop is None or crop.size == 0:
            return BattleTextObservation(candidates=[])
        self._log_frame_buffer.push_if_text(crop)
        buffer_frames = self._log_frame_buffer.frames()
        candidates = []
        if buffer_frames:
            temporal = read_battle_log_candidate(
                buffer_frames,
                self._get_ocr_reader(),
                min_conf=_LOG_MIN_CONF,
            )
            if temporal.text:
                candidates.append(temporal)

        temporal_confidence = candidates[0].confidence if candidates else None
        if not candidates or (
            len(buffer_frames) > 1
            and (temporal_confidence is None or temporal_confidence < 0.80)
        ):
            single = read_text_candidate(
                crop,
                self._get_ocr_reader(),
                min_conf=_LOG_MIN_CONF,
            )
            if single.text and all(single.text != candidate.text for candidate in candidates):
                candidates.append(single)
        return BattleTextObservation(candidates=candidates, image=crop.copy())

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

    def _ocr_crop(
        self,
        crop: np.ndarray,
        *,
        allowlist: str | None = None,
        paragraph: bool = True,
    ) -> str:
        if not self.ocr_enabled or crop.size == 0:
            return ""
        gray = self.preprocess_for_ocr(crop)
        reader = self._get_ocr_reader()
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        kwargs: dict[str, Any] = {"detail": 0, "paragraph": paragraph}
        if allowlist:
            kwargs["allowlist"] = allowlist
        try:
            lines = reader.readtext(rgb, **kwargs)
        except TypeError:
            # Tiny fake readers used by offline tests and older EasyOCR builds
            # may not accept ``allowlist``; the crop remains digit-tight, so a
            # fallback call is still safe.
            kwargs.pop("allowlist", None)
            lines = reader.readtext(rgb, **kwargs)
        return " ".join(str(line) for line in lines).strip()

    # Max allowed discrepancy (percentage points) between OCR exact ally HP
    # fraction and a calibrated full-width visual HP bar right-edge estimate.
    _ALLY_HP_BAR_CROSSCHECK_MAX_DIFF_PP = 20.0

    def read_missing_ally_fraction(self, frame: np.ndarray, index: int) -> tuple[int, int] | None:
        """Retry a missing command-menu read at native scale using both sides of the fraction."""
        crop = self._crop_region(frame, f"player_active_hp_slot_{'ab'[index]}")
        if not self.ocr_enabled or crop is None or not crop.size:
            return None
        return parse_hp_text(crop, self._get_ocr_reader(), scale=1, min_conf=_HP_MIN_CONF, require_fraction=True)

    def has_communication_message(self, frame: np.ndarray) -> bool:
        """Check centered text only when the transition could contain the white banner lettering."""
        if not self.ocr_enabled:
            return False
        h, w = frame.shape[:2]
        crop = frame[299*h//1080:352*h//1080, 840*w//1920:1080*w//1920]
        if not crop.size:
            return False
        bright = crop.min(axis=2) > 180
        if not (0.35 <= bright.any(axis=0).mean() <= 0.85 and 0.3 <= bright.any(axis=1).mean() <= 0.9):
            return False
        return re.sub("[^a-z]", "", self._ocr_crop(crop).lower()) == "communicating"

    def _read_ally_hp(
        self,
        hp_crop: np.ndarray | None,
        known_max: int | None,
        *,
        bar_crop: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Ally slots show ``current/max`` numerals; parse and cross-check the fraction."""
        empty = {
            "hp": None,
            "max_hp": None,
            "hp_percent": None,
            "hp_text": "",
            "hp_bar_present": False,
            "hp_confidence": 0.0,
            "hp_source": "unavailable",
        }
        if hp_crop is None or hp_crop.size == 0 or not self.ocr_enabled:
            return empty
        parsed = parse_hp_text(
            hp_crop, self._get_ocr_reader(), known_max=known_max, min_conf=_HP_MIN_CONF
        )
        if parsed is None:
            return empty
        cur, mx = parsed
        if mx <= 0 or mx > 450 or cur < 0 or cur > mx:
            return {**empty, "hp_source": "ally_invalid_fraction"}
        pct = 100.0 * cur / mx
        bar_check_crop = bar_crop if (bar_crop is not None and bar_crop.size > 0) else hp_crop
        bar_visible = hp_bar_present(bar_check_crop)
        bar_pct: float | None = None
        if bar_visible:
            bar_pct = get_hp_bar_right_edge(bar_check_crop) * 100.0
            if (
                bar_crop is not None
                and abs(pct - bar_pct) > self._ALLY_HP_BAR_CROSSCHECK_MAX_DIFF_PP
            ):
                return {
                    **empty,
                    "hp_bar_present": True,
                    "hp_source": "ally_bar_contradiction",
                    "hp_bar_percent": bar_pct,
                }
        return {
            "hp": cur,
            "max_hp": mx,
            "hp_percent": pct,
            "hp_text": f"{cur}/{mx}",
            "hp_bar_present": True,
            "hp_confidence": 0.90,
            "hp_source": "ally_fraction_ocr",
            **({"hp_bar_percent": bar_pct} if bar_pct is not None else {}),
        }

    def _read_enemy_hp(
        self, hp_crop: np.ndarray | None, *, max_bar_frac: float = 0.75
    ) -> dict[str, Any]:
        """Enemy slots show a ``NN%`` readout; fall back to bar colour masking."""
        empty = {
            "hp": None,
            "max_hp": None,
            "hp_percent": None,
            "hp_text": "",
            "hp_bar_present": False,
            "hp_confidence": 0.0,
            "hp_source": "unavailable",
        }
        if hp_crop is None or hp_crop.size == 0:
            return empty
        # Gate OCR on bar geometry first. Bright scenery in an empty opponent
        # slot can resemble digits *and* HP colours (the singleton Charizard
        # arena capture produced a confident-looking 99%); OCR alone must never
        # resurrect a stale opponent.
        if not hp_bar_present(hp_crop, max_frac=max_bar_frac):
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
                "hp_confidence": 0.85,
                "hp_source": "enemy_percent_ocr",
            }
        # Colour-mask fallback once the bar-geometry gate above has passed.
        bar_pct = get_hp_percentage_from_bar(hp_crop) * 100.0
        return {
            "hp": None,
            "max_hp": None,
            "hp_percent": bar_pct,
            "hp_text": f"~{int(round(bar_pct))}%",
            "hp_bar_present": True,
            "hp_confidence": 0.55,
            "hp_source": "enemy_bar_geometry",
        }

    @staticmethod
    def _unavailable_slot(*, reason: str = "unavailable") -> dict[str, Any]:
        return {
            "species_id": "unknown",
            "species_confidence": 0.0,
            "species_confidence_kind": reason,
            "species_margin": None,
            "species_candidates": [],
            "name": None,
            "hp_text": "",
            "hp": None,
            "max_hp": None,
            "hp_percent": None,
            "hp_bar_present": False,
            "hp_confidence": 0.0,
            "hp_source": reason,
        }

    def _extract_slot(
        self,
        frame: np.ndarray,
        hp_key: str,
        sprite_key: str | None,
        *,
        is_enemy: bool = False,
        known_max: int | None = None,
        name_key: str | None = None,
        bar_key: str | None = None,
        max_bar_frac: float = 0.75,
    ) -> dict[str, Any]:
        hp_crop = self._crop_region(frame, hp_key)
        sprite_crop = self._crop_region(frame, sprite_key) if sprite_key else None
        bar_crop = self._crop_region(frame, bar_key) if bar_key else None

        if is_enemy:
            hp = self._read_enemy_hp(hp_crop, max_bar_frac=max_bar_frac)
        elif bar_crop is not None:
            hp = self._read_ally_hp(hp_crop, known_max, bar_crop=bar_crop)
        else:
            hp = self._read_ally_hp(hp_crop, known_max)

        # Identify the on-field mon by its icon. With a known closed set (our 6, or
        # the enemy's team-preview set) we restrict candidates to that set *and its
        # Mega/Primal forms* (exclude_forms off), then canonicalize a recognized
        # mega back to its roster base. Without a closed set we stay full-dex with
        # battle-only forms excluded (the prior behavior). The nameplate is only a
        # fallback hint for our side because trainers can nickname their mons.
        name: str | None = None
        name_text: str | None = None
        if is_enemy:
            allowed = self._enemy_team_keys or None
            mega_to_base = self._enemy_mega_to_base
            if name_key and name_key in self.regions:
                self._last_nameplate_raw = None
                name = self._read_nameplate_species(frame, name_key, is_enemy=True)
                name_text = getattr(self, "_last_nameplate_raw", None)
            # Empty opponent HUD slot guard (e.g. 2v1 late-game after 3rd opponent faints):
            # Real Champions opponent cards have a saturated magenta/pink nameplate header
            # (~0.85-0.90 magenta fraction), whereas glowing orange/yellow stadium flames
            # behind an empty slot fool enemy_bar_geometry (~0.003 magenta, no % OCR, no name).
            if (
                name_key in ("opp_active_name_slot_a", "opp_active_name_slot_b")
                and not name
                and hp.get("hp_source") != "enemy_percent_ocr"
            ):
                nc = self._crop_region(frame, name_key)
                if nc is not None and nc.size > 0 and nc.ndim == 3 and float(nc.mean()) > 15.0:
                    hsv_nc = cv2.cvtColor(nc, cv2.COLOR_BGR2HSV)
                    mag_frac = float(
                        (
                            (hsv_nc[:, :, 0] >= 125)
                            & (hsv_nc[:, :, 0] <= 175)
                            & (hsv_nc[:, :, 1] >= 80)
                            & (hsv_nc[:, :, 2] >= 70)
                        ).mean()
                    )
                    if mag_frac < 0.25:
                        return self._unavailable_slot(reason="empty_enemy_card")
        else:
            allowed = self._own_team_keys or None
            mega_to_base = self._own_mega_to_base
            name = self._read_nameplate_species(frame, name_key)
        species_evidence = self._identify_sprite_evidence(
            sprite_crop,
            exclude_forms=allowed is None,
            allowed=allowed,
        )
        raw_species_id = str(species_evidence["species_id"])
        species_id = self._canon_species(raw_species_id, mega_to_base)
        species_confidence = float(species_evidence.get("species_confidence", 0.0) or 0.0)
        species_confidence_kind = str(
            species_evidence.get("species_confidence_kind", "unavailable")
        )
        # Fail closed on zero-confidence sprite guesses (e.g. empty floor slots
        # in singles or occluded HUD crops where the chosen id has no probability
        # mass among ranked candidates), or weak pHash guesses on empty slots
        # with no HP bar and no nameplate.
        if species_id != "unknown" and (
            species_confidence <= 0.0
            or (
                species_confidence_kind == "phash_1_minus_distance"
                and not hp.get("hp_bar_present")
                and not name
                and species_confidence < 0.35
            )
        ):
            raw_species_id = "unknown"
            species_id = "unknown"
            species_confidence = 0.0
            species_confidence_kind = "low_confidence_rejected"

        # Closed-set nameplate fallback / disambiguation: on target-overlay cards,
        # occluded sprites, or M-D newcomers / Mega forms absent from species_cls.pt
        # (e.g. Mega Froslass misclassified as Primarina at low CNN probability),
        # an exact closed-set nameplate OCR read is authoritative over a weak sprite guess.
        if name and (
            species_id == "unknown"
            or (species_confidence_kind != "cnn_probability" and species_confidence < 0.55)
            or (species_id != name and species_confidence < 0.85)
        ):
            species_id = name
            if self._canon_species(raw_species_id, mega_to_base) != name:
                raw_species_id = name
            species_confidence = 0.85
            species_confidence_kind = "nameplate_closed_set"

        species_candidates = []
        for candidate in species_evidence.get("species_candidates") or []:
            row = dict(candidate)
            row["species_id"] = self._canon_species(
                str(row.get("species_id") or "unknown"), mega_to_base
            )
            species_candidates.append(row)

        out: dict[str, Any] = {
            "species_id": species_id,
            "raw_species_id": raw_species_id,
            "species_confidence": species_confidence,
            "species_confidence_kind": species_confidence_kind,
            "species_margin": species_evidence.get("species_margin"),
            "species_candidates": species_candidates,
            "name": name,
            "name_text": name_text,
            "hp_text": hp["hp_text"],
            "hp": hp["hp"],
            "max_hp": hp["max_hp"],
            "hp_percent": hp["hp_percent"],
            "hp_bar_present": bool(hp.get("hp_bar_present", False)),
            "hp_confidence": float(hp.get("hp_confidence") or 0.0),
            "hp_source": str(hp.get("hp_source") or "unavailable"),
        }
        if "hp_bar_percent" in hp:
            out["hp_bar_percent"] = hp["hp_bar_percent"]
        return out

    _TARGET_OVERLAY_SLOT_SPECS: tuple[tuple[str, str, str, str | None, str | None, bool], ...] = (
        (
            "player_slot_a",
            "target_overlay_player_hp_slot_a",
            "target_overlay_player_sprite_slot_a",
            "target_overlay_player_name_slot_a",
            "target_overlay_player_bar_slot_a",
            False,
        ),
        (
            "player_slot_b",
            "target_overlay_player_hp_slot_b",
            "target_overlay_player_sprite_slot_b",
            "target_overlay_player_name_slot_b",
            "target_overlay_player_bar_slot_b",
            False,
        ),
        (
            "opp_slot_a",
            "target_overlay_opp_hp_slot_a",
            "target_overlay_opp_sprite_slot_a",
            "target_overlay_opp_name_slot_a",
            None,
            True,
        ),
        (
            "opp_slot_b",
            "target_overlay_opp_hp_slot_b",
            "target_overlay_opp_sprite_slot_b",
            "target_overlay_opp_name_slot_b",
            None,
            True,
        ),
    )

    def extract_target_overlay_data(self, frame: np.ndarray) -> dict[str, Any]:
        """Read active slots from the 2x2 target-selection overlay coordinates.

        The target overlay covers/occludes the standard bottom battle HUD. Never
        fall back to bottom-HUD coordinates here: if target-overlay regions are
        not calibrated for the active client build, fail closed with unknown /
        unavailable slots instead of hallucinating identities or 0/0 HP.
        """
        data: dict[str, Any] = {}
        for slot_name, hp_key, sprite_key, name_key, bar_key, is_enemy in self._TARGET_OVERLAY_SLOT_SPECS:
            configured = any(
                key is not None and key in self.regions
                for key in (hp_key, sprite_key, name_key)
            )
            if not configured:
                data[slot_name] = self._unavailable_slot(reason="target_overlay_uncalibrated")
                continue
            data[slot_name] = self._extract_slot(
                frame,
                hp_key,
                sprite_key if sprite_key in self.regions else None,
                is_enemy=is_enemy,
                name_key=name_key if (name_key and name_key in self.regions) else None,
                bar_key=bar_key if (bar_key and bar_key in self.regions) else None,
                max_bar_frac=0.98 if is_enemy else 0.75,
            )
        return data

    def extract_battle_data(
        self,
        frame: np.ndarray,
        *,
        state: GameState | None = None,
    ) -> dict[str, Any]:
        """Read active battle slots in the coordinate space of the current menu."""
        if state == "TARGET_SELECTION":
            return self.extract_target_overlay_data(frame)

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
                frame,
                "opp_active_hp_slot_a",
                "opp_active_sprite_slot_a",
                is_enemy=True,
                name_key="opp_active_name_slot_a",
            ),
            "opp_slot_b": self._extract_slot(
                frame,
                "opp_active_hp_slot_b",
                "opp_active_sprite_slot_b",
                is_enemy=True,
                name_key="opp_active_name_slot_b",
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

    def _preview_selection_digit(
        self,
        frame: np.ndarray,
        slot_index: int,
        *,
        layout: str = "standing_by",
    ) -> dict[str, Any]:
        """Read the large numbered badge on one manually selected preview row.

        The badge is intentionally cropped from the left edge of the card rather
        than OCR'ing the species name or held-item icons.  Unselected rows have
        no badge, so an empty result is meaningful.
        """
        spec = self.teampreview_regions.get(f"roster_slot_{slot_index}")
        if not isinstance(spec, (list, tuple)) or len(spec) != 2:
            return {
                "slot": slot_index,
                "layout": layout,
                "order": None,
                "text": "",
                "status": "unavailable",
            }
        x, y = (int(spec[0]), int(spec[1]))
        layout_spec = next(
            (candidate for candidate in self._PREVIEW_BADGE_LAYOUTS if candidate[0] == layout),
            None,
        )
        if layout_spec is None:
            return {
                "slot": slot_index,
                "layout": layout,
                "order": None,
                "text": "",
                "status": "unavailable",
                "reason": "unknown_preview_badge_layout",
            }
        _, x_offset, y_offset, width, height = layout_spec
        crop_box = [x + x_offset, y + y_offset, width, height]
        crop = self._crop_box(frame, crop_box)
        if crop is None or crop.size == 0 or not self.ocr_enabled:
            return {
                "slot": slot_index,
                "layout": layout,
                "order": None,
                "text": "",
                "status": "unavailable",
                "crop_box": crop_box,
            }
        try:
            text = self._ocr_crop(crop, allowlist="123456", paragraph=False)
        except TypeError:
            # Compatibility with small test/fallback perception providers that
            # still expose the pre-v2 ``_ocr_crop(crop)`` signature. The crop is
            # already badge-tight, so retrying without optional OCR kwargs stays
            # sufficiently constrained.
            try:
                text = self._ocr_crop(crop)
            except Exception as exc:  # OCR must never break the control loop.
                return {
                    "slot": slot_index,
                    "layout": layout,
                    "order": None,
                    "text": "",
                    "status": "error",
                    "error": repr(exc),
                    "crop_box": crop_box,
                }
        except Exception as exc:  # OCR must never break the control loop.
            return {
                "slot": slot_index,
                "layout": layout,
                "order": None,
                "text": "",
                "status": "error",
                "error": repr(exc),
                "crop_box": crop_box,
            }
        # Prefer a standalone digit; fall back to the first valid digit for OCR
        # strings such as ``"1."`` or a stray confidence suffix.
        standalone = re.findall(r"(?<!\d)([1-6])(?!\d)", text or "")
        digits = standalone or re.findall(r"[1-6]", text or "")
        order = int(digits[0]) if len(digits) == 1 else None
        return {
            "slot": slot_index,
            "layout": layout,
            "order": order,
            "text": text,
            "status": "ok" if order is not None else "unreadable",
            "crop_box": crop_box,
        }

    def read_manual_preview_selection(
        self,
        frame: np.ndarray,
        *,
        expected: int | None = None,
    ) -> dict[str, Any]:
        """Recover the operator's numbered Bring-4 selection from final preview.

        ``slots`` are physical roster rows (1--6) sorted by the on-screen order
        badges.  A result is ``ready`` only when exactly the required number of
        unique badges ``1..N`` is visible.  This is deliberately fail-closed:
        the preview model recommendation is never substituted for a manual pick.
        """
        counter = self._read_preview_counter(frame)
        required = int(counter.get("required") or 0) if counter else 0
        if required <= 0 and expected is not None:
            required = int(expected)
        if required <= 0:
            # Doubles is the only live manual-shadow use today, but returning a
            # pending result allows callers to keep polling until OCR sees N/M.
            required = 4

        # Read both layouts.  A layout is a candidate only when it independently
        # yields one complete, unique 1..N permutation; this prevents a stray
        # digit from the species/item panel in the other layout from being used.
        layout_reads: dict[str, list[dict[str, Any]]] = {}
        valid_layouts: list[dict[str, Any]] = []
        for layout_name, *_ in self._PREVIEW_BADGE_LAYOUTS:
            row_reads = [
                self._preview_selection_digit(frame, slot, layout=layout_name)
                for slot in range(1, 7)
            ]
            layout_reads[layout_name] = row_reads
            ordered = [
                row
                for row in row_reads
                if isinstance(row.get("order"), int)
                and 1 <= int(row["order"]) <= required
            ]
            orders = [int(row["order"]) for row in ordered]
            if len(ordered) == required and set(orders) == set(range(1, required + 1)):
                valid_layouts.append(
                    {
                        "layout": layout_name,
                        "rows": row_reads,
                        "ordered": ordered,
                        "orders": orders,
                    }
                )

        # Keep the legacy ``rows`` shape useful for diagnostics when no layout
        # is valid; callers can inspect both full attempts via ``layouts``.
        row_reads = layout_reads.get(
            "standing_by",
            [self._preview_selection_digit(frame, slot) for slot in range(1, 7)],
        )
        selected_count = int(counter.get("selected") or 0) if counter else 0
        if not counter:
            selected_count = max(
                (len(candidate["ordered"]) for candidate in valid_layouts),
                default=0,
            )
        diagnostic_ordered = valid_layouts[0]["ordered"] if valid_layouts else []
        result: dict[str, Any] = {
            "status": "pending",
            "required": required,
            "selected": selected_count,
            "counter": counter,
            "rows": row_reads,
            "selected_rows": [int(row["slot"]) for row in diagnostic_ordered],
            "layouts": {
                name: rows for name, rows in layout_reads.items()
            },
        }
        if counter and selected_count < required:
            result["reason"] = "selection_in_progress"
            return result
        if not valid_layouts:
            result["reason"] = "selection_badge_count"
            if any(
                sum(
                    1
                    for row in rows
                    if isinstance(row.get("order"), int)
                    and 1 <= int(row["order"]) <= required
                )
                > required
                for rows in layout_reads.values()
            ):
                result["status"] = "unavailable"
            return result

        # More than one layout may be readable on an animation frame.  It is
        # still safe when both describe the exact same physical permutation;
        # differing permutations remain fail-closed as ambiguous.
        permutations = {
            tuple(sorted((int(row["slot"]), int(row["order"])) for row in candidate["ordered"]))
            for candidate in valid_layouts
        }
        if len(permutations) != 1:
            result["status"] = "unavailable"
            result["reason"] = "selection_layout_ambiguous"
            return result
        chosen = valid_layouts[0]
        ordered = sorted(chosen["ordered"], key=lambda row: int(row["order"]))
        result["status"] = "ready"
        result["slots"] = [int(row["slot"]) for row in ordered]
        result["layout"] = chosen["layout"]
        result["layout_candidates"] = [candidate["layout"] for candidate in valid_layouts]
        # Keep the badge order canonical in the returned payload even though
        # ``row_reads`` is collected in physical (top-to-bottom) slot order.
        result["order"] = [int(row["order"]) for row in ordered]
        return result

    # Descriptive alias used by callers that do not distinguish manual from
    # model-selected preview rows.
    read_preview_selection = read_manual_preview_selection
