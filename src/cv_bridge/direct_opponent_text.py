"""Impute opponent A/B from native subtitle text. Never reads opponent PokemonData."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from poke_env.data import to_id_str
from config.regulation import REGULATION

from src.core.data.roster_profile import roster_species_key
from src.core.data.species_forms import (
    public_form_alternatives,
    public_form_base,
    resolve_public_form,
    resolve_public_form_from_effectiveness,
)
from src.cv_bridge.battle_log_parser import _display_name_for_id, _load_species_vocab
from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.direct_text import plain_text

_SLOTS = ("A", "B")
_TERRAIN_SEEDS = frozenset({"electricseed", "grassyseed", "mistyseed", "psychicseed"})
_SKIP_PHASES = frozenset({"initial"})
_SKIP_SUBSTRINGS = ("this move",)
_MEGA_INTO = re.compile(
    r"into\s+(?:mega\s+)?(?P<forme>.+?)\s*!?\s*$",
    re.IGNORECASE,
)


def public_species(name: str | None) -> tuple[str, str] | None:
    """Map a public log name to a dex id. Prefix only; no OCR fuzzy matching."""

    raw = str(name or "").strip().rstrip("!.")
    if not raw:
        return None
    vocab = _load_species_vocab()
    words = raw.split()
    if words and words[0].lower() == "mega" and len(words) > 1:
        rest = words[1:]
        tail = rest[-1].lower() if rest else ""
        if tail in {"x", "y", "z"} and len(rest) > 1:
            base = public_species(" ".join(rest[:-1]))
            if base is not None:
                suffix = {"x": "megax", "y": "megay", "z": "megaz"}[tail]
                forme = f"{base[0]}{suffix}"
                if forme in vocab:
                    return forme, f"Mega {base[1]} {tail.upper()}"
        base = public_species(" ".join(rest))
        if base is None:
            return None
        forme = _unique_mega_id(base[0])
        if forme:
            return forme, f"Mega {base[1]}"
        return base
    for count in range(len(words), 0, -1):
        chunk = " ".join(words[:count])
        species_id = to_id_str(chunk)
        if species_id and species_id in vocab:
            return species_id, _display_name_for_id(species_id, chunk)
    return None


def _unique_mega_id(base_id: str, *, stone_id: str = "") -> str | None:
    vocab = _load_species_vocab()
    if not base_id:
        return None
    stone = to_id_str(stone_id)
    if stone:
        mapped = _mega_id_from_stone(base_id, stone, vocab)
        if mapped:
            return mapped
    mega = f"{base_id}mega"
    megax = f"{base_id}megax"
    megay = f"{base_id}megay"
    megaz = f"{base_id}megaz"
    # Lucario has both Mega and Mega-Z; Charizard has X/Y. Do not guess.
    if megaz in vocab and mega in vocab:
        return None
    if megax in vocab or megay in vocab:
        return None
    if mega in vocab:
        return mega
    matches = [
        item for item in vocab
        if item.startswith(base_id) and "mega" in item and item != base_id
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _mega_id_from_stone(base_id: str, stone_id: str, vocab: set[str]) -> str | None:
    if stone_id.endswith("itez") and f"{base_id}megaz" in vocab:
        return f"{base_id}megaz"
    if stone_id.endswith("itex") and f"{base_id}megax" in vocab:
        return f"{base_id}megax"
    if stone_id.endswith("itey") and f"{base_id}megay" in vocab:
        return f"{base_id}megay"
    if stone_id.endswith("ite") and f"{base_id}mega" in vocab:
        return f"{base_id}mega"
    try:
        from src.battle_helper.dex import get_dex

        mapped = get_dex().mega_species_for(base_id, stone_id)
    except Exception:
        mapped = None
    if mapped:
        forme = to_id_str(mapped)
        if forme in vocab:
            return forme
    return None


def _mega_from_text(raw: str, base_id: str, *, stone_id: str = "", form_name: str = "") -> str | None:
    resolved = public_species(form_name) if form_name else None
    if resolved and resolved[0] != base_id and "mega" in resolved[0]:
        return resolved[0]
    match = _MEGA_INTO.search(plain_text(raw).replace("\u2019", "'").replace("\u2018", "'"))
    if match:
        resolved = public_species(match.group("forme"))
        if resolved and resolved[0] != base_id and "mega" in resolved[0]:
            return resolved[0]
    return _unique_mega_id(base_id, stone_id=stone_id)


def species_can_unburden(species: str) -> bool:
    """True when the species can legally have Unburden in this format."""

    try:
        from src.battle_helper.dex import get_dex, to_id

        names = get_dex().species_ability_names(species)
    except Exception:
        return False
    return "unburden" in {to_id(name) for name in names}


@dataclass
class OpponentSlot:
    species: str
    label: str
    fainted: bool = False
    pending_leave: bool = False
    mega: bool = False
    current_species: str = ""
    boosts: dict[str, int] = field(default_factory=dict)
    ability: str = ""
    item: str = ""
    item_absent: bool = False
    revealed_items: list[str] = field(default_factory=list)
    species_candidates: tuple[str, ...] = ()
    revealed_moves: list[str] = field(default_factory=list)
    volatiles: list[str] = field(default_factory=list)
    native_identity_candidate: dict[str, Any] | None = None

    def export(self) -> dict[str, Any]:
        row: dict[str, Any] = {
            "species": self.species,
            "label": self.label,
            "fainted": self.fainted,
            "mega": self.mega,
        }
        if self.current_species:
            row["current_species"] = self.current_species
        if self.boosts:
            row["boosts"] = dict(self.boosts)
        if self.ability:
            row["ability"] = self.ability
        if self.item:
            row["item"] = self.item
        if self.item_absent:
            row["item_absent"] = True
        if self.revealed_items:
            row["revealed_items"] = list(self.revealed_items)
        if self.species_candidates:
            row["species_candidates"] = list(self.species_candidates)
        if self.revealed_moves:
            row["revealed_moves"] = list(self.revealed_moves)
        if self.volatiles:
            row["volatiles"] = list(self.volatiles)
        if self.native_identity_candidate is not None:
            row["native_identity_candidate"] = dict(self.native_identity_candidate)
        return row


@dataclass
class OpponentTextField:
    """Opponent field from native send-out / switch / faint / mega lines."""

    slots: dict[str, OpponentSlot | None] = field(
        default_factory=lambda: {"A": None, "B": None}
    )
    _last_key: tuple[Any, ...] | None = None
    _established: bool = False
    _continuous: bool = True
    _gap_reason: str = ""
    _gap_count: int = 0
    # Mega forme, stone, and revealed moves survive a switch. The active slot
    # does not: a replacement send-out builds a fresh slot.
    _mega_memory: dict[str, dict[str, Any]] = field(default_factory=dict)
    _form_memory: dict[str, str] = field(default_factory=dict)
    _pending_player_move: str = ""
    format_id: str = REGULATION.doubles_format

    @property
    def active_labels(self) -> tuple[str, ...]:
        return ("A",) if self.format_id == REGULATION.singles_format else _SLOTS

    def set_format_id(self, format_id: str) -> None:
        if format_id not in {REGULATION.singles_format, REGULATION.doubles_format}:
            raise ValueError("Unsupported opponent field format")
        if format_id != self.format_id:
            self.format_id = format_id
            self.reset()

    def reset(self) -> None:
        self.slots = {"A": None, "B": None}
        self._mega_memory = {}
        self._form_memory = {}
        self._pending_player_move = ""
        self._last_key = None
        self._established = False
        self._continuous = True
        self._gap_reason = ""
        self._gap_count = 0

    def invalidate(self, reason: str) -> None:
        """Discard persistent text state after a known capture discontinuity.

        Subtitle absence is never negative evidence.  Once the journal reports a
        gap, keeping the previous occupants/reveals would silently pretend that no
        switch or transition occurred inside it.  A later complete two-lead line
        can establish a fresh field without repairing the missing history.
        """

        self.slots = {"A": None, "B": None}
        self._mega_memory = {}
        self._form_memory = {}
        self._pending_player_move = ""
        self._last_key = None
        self._established = False
        self._continuous = False
        self._gap_reason = str(reason or "capture_gap")
        self._gap_count += 1

    def health(self) -> dict[str, Any]:
        complete = self._continuous and self._established and all(
            self.slots[label] is not None for label in self.active_labels
        )
        return {
            "capture_continuous": self._continuous,
            "field_established": self._established,
            "state_complete": complete,
            "gap_reason": self._gap_reason or None,
            "gap_count": self._gap_count,
        }

    def consume_archive_record(
        self,
        record: Mapping[str, Any],
        *,
        player_species: set[str] | frozenset[str] = (),
    ) -> None:
        """Consume one PCB archive record using the same live-state reducer."""

        kind = record.get("kind")
        if kind == "health" and record.get("status") in {"gap", "degraded"}:
            self.invalidate(str(record.get("reason") or record.get("status")))
            return
        if kind != "observation":
            return
        data = record.get("data") if isinstance(record.get("data"), Mapping) else {}
        event = data.get("interpretation")
        raw_text = data.get("text") if isinstance(data.get("text"), str) else ""
        self.apply(event, raw_text=raw_text, player_species=player_species)

    def export(self) -> dict[str, dict[str, Any]]:
        return {
            label: slot.export()
            for label, slot in self.slots.items()
            if slot is not None
        }

    def consume_journal_row(
        self,
        row: Mapping[str, Any],
        *,
        player_species: set[str] | frozenset[str] = (),
    ) -> None:
        if row.get("kind") != "ui_text_candidate":
            return
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        phase = payload.get("phase")
        if phase in _SKIP_PHASES:
            return
        raw = payload.get("text")
        if not isinstance(raw, str) or not raw:
            return
        text = plain_text(raw)
        if not text or any(part in text.lower() for part in _SKIP_SUBSTRINGS):
            return
        key = (payload.get("object"), text)
        if key == self._last_key:
            return
        event = parse_direct_log_event(text)
        if event is None:
            return
        self._last_key = key
        self.apply(event, raw_text=text, player_species=player_species)

    def apply(
        self,
        event: Mapping[str, Any] | None,
        *,
        raw_text: str = "",
        player_species: set[str] | frozenset[str] = (),
    ) -> None:
        if not isinstance(event, Mapping):
            return
        kind = event.get("type")
        if kind == "flavor" and event.get("kind") == "effectiveness":
            self._apply_effectiveness(raw_text)
            return
        if kind == "sent_out" and event.get("is_opponent"):
            self._pending_player_move = ""
            self._apply_sent_out(event)
            return
        if kind == "switch_out" and event.get("is_opponent"):
            self._pending_player_move = ""
            self._apply_leave(event, fainted=False)
            return
        if kind == "faint":
            self._apply_faint(event, player_species=set(player_species))
            return
        if kind == "mega_evolve" and event.get("is_opponent"):
            self._apply_mega(event, raw_text=raw_text)
            return
        if kind == "stat_boost":
            self._apply_boost(event, player_species=set(player_species))
            return
        if kind == "ability_item":
            self._apply_ability_item(event, player_species=set(player_species))
            return
        if kind == "item_lost":
            self._apply_item_lost(event, player_species=set(player_species))
            return
        if kind == "move":
            self._pending_player_move = (
                to_id_str(str(event.get("move") or event.get("move_name") or ""))
                if not event.get("is_opponent") else ""
            )
            self._apply_move(event, player_species=set(player_species))
            return
        if kind == "flavor" and event.get("kind") == "battle_end":
            self.reset()

    def note_native_identity_candidate(
        self,
        event: Mapping[str, Any] | None,
        candidate: Mapping[str, Any] | None,
        *,
        player_species: set[str] | frozenset[str] = (),
    ) -> None:
        """Attach non-authoritative public icon evidence to one known holder."""

        if (not isinstance(event, Mapping) or not isinstance(candidate, Mapping) or
                candidate.get("identity_authority") is not False or
                candidate.get("semantic_mapping_reviewed") is not False):
            return
        slot = self._opponent_slot_for_event(event, player_species=set(player_species))
        if slot is None:
            return
        incoming = dict(candidate)
        previous = slot.native_identity_candidate
        if not isinstance(previous, Mapping):
            slot.native_identity_candidate = incoming
            return
        identity_keys = (
            "species_no_candidate", "form_id_candidate",
            "gender_code_candidate", "is_shiny_candidate",
        )
        if all(previous.get(key) == incoming.get(key) for key in identity_keys):
            bases = {
                str(value)
                for value in (
                    previous.get("evidence_basis"), incoming.get("evidence_basis"),
                    *(previous.get("corroborating_evidence") or ()),
                )
                if value
            }
            merged = dict(previous)
            merged["corroborating_evidence"] = sorted(bases)
            slot.native_identity_candidate = merged
            return
        slot.native_identity_candidate = {
            "identity_conflict": True,
            "candidates": [dict(previous), incoming],
            "semantic_mapping_reviewed": False,
            "identity_authority": False,
        }

    def _apply_sent_out(self, event: Mapping[str, Any]) -> None:
        names = [
            name for name in (event.get("species_names") or event.get("species") or ())
            if isinstance(name, str) and name.strip()
        ]
        resolved: list[tuple[str, str]] = []
        for name in names:
            item = public_species(name)
            if item is None:
                return
            resolved.append(item)
        if len(resolved) >= 2 and self.format_id == REGULATION.singles_format:
            return
        if len(resolved) >= 2:
            self._replace_slot("A", *resolved[0])
            self._replace_slot("B", *resolved[1])
            self._established = True
            self._continuous = True
            self._gap_reason = ""
            return
        if len(resolved) != 1:
            return
        species, label = resolved[0]
        target = self._unique_entry_slot(species)
        if target is None:
            return
        self._replace_slot(target, species, label)
        if all(self.slots[item] is not None for item in self.active_labels):
            self._established = True
            self._continuous = True
            self._gap_reason = ""

    def _apply_leave(self, event: Mapping[str, Any], *, fainted: bool) -> None:
        species = self._event_species(event)
        if species is None:
            return
        label = self._unique_slot_for_species(species)
        if label is None:
            return
        slot = self.slots[label]
        if slot is None:
            return
        if fainted:
            slot.fainted = True
            slot.pending_leave = True
            return
        slot.pending_leave = True

    def _apply_faint(
        self,
        event: Mapping[str, Any],
        *,
        player_species: set[str],
    ) -> None:
        targets = event.get("targets")
        rows = targets if isinstance(targets, list) and targets else [event]
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            species = self._event_species(row)
            if species is None:
                continue
            on_field = self._unique_slot_for_species(species)
            if row.get("is_opponent"):
                if on_field is not None:
                    self._apply_leave(row, fainted=True)
                continue
            if on_field is None:
                continue
            if species in player_species:
                continue
            self._apply_leave(row, fainted=True)

    def _apply_mega(self, event: Mapping[str, Any], *, raw_text: str) -> None:
        species = self._event_species(event)
        if species is None:
            return
        label = self._unique_slot_for_species(species)
        if label is None:
            return
        slot = self.slots[label]
        if slot is None:
            return
        slot.mega = True
        stone_id = str(event.get("stone_id") or to_id_str(str(event.get("stone") or "")))
        if stone_id:
            slot.item = stone_id
            slot.item_absent = False
            if stone_id not in slot.revealed_items:
                slot.revealed_items.append(stone_id)
        forme = _mega_from_text(
            raw_text,
            slot.species,
            stone_id=stone_id,
            form_name=str(event.get("form") or ""),
        )
        current = slot.current_species or ""
        if current.endswith("megaz") and forme and not forme.endswith("megaz"):
            return
        if forme:
            slot.current_species = forme
            if forme != slot.species:
                display = ""
                try:
                    from src.battle_helper.dex import get_dex

                    named = get_dex().species(forme)
                    display = str((named or {}).get("name") or "")
                except Exception:
                    display = ""
                slot.label = display or _display_name_for_id(forme, slot.label)

    def _apply_boost(
        self,
        event: Mapping[str, Any],
        *,
        player_species: set[str],
    ) -> None:
        amount = event.get("amount")
        stats = event.get("stats") or ()
        if type(amount) is not int or amount == 0 or not isinstance(stats, (list, tuple)):
            return
        rows = event.get("targets") if isinstance(event.get("targets"), list) else [event]
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            slot = self._opponent_slot_for_event(
                row if row.get("target_name") or row.get("target") else event,
                player_species=player_species,
            )
            if slot is None:
                continue
            for stat in stats:
                key = to_id_str(str(stat or ""))
                if key not in {"atk", "def", "spa", "spd", "spe", "accuracy", "evasion"}:
                    continue
                slot.boosts[key] = max(-6, min(6, int(slot.boosts.get(key, 0)) + amount))

    def _apply_ability_item(
        self,
        event: Mapping[str, Any],
        *,
        player_species: set[str],
    ) -> None:
        subtype = event.get("subtype")
        name_id = str(event.get("name_id") or to_id_str(str(event.get("name") or "")))
        if not name_id:
            return
        slot = self._opponent_slot_for_event(event, player_species=player_species)
        if slot is None:
            return
        if subtype == "ability":
            slot.ability = name_id
            if name_id != "unburden":
                slot.volatiles = [item for item in slot.volatiles if item != "unburden"]
            elif slot.item_absent and "unburden" not in slot.volatiles:
                slot.volatiles.append("unburden")
            self._resolve_slot_form(slot)
        elif subtype == "item":
            if name_id in _TERRAIN_SEEDS:
                self._consume_held_item(slot, name_id)
                return
            slot.item = name_id
            slot.item_absent = False
            if name_id not in slot.revealed_items:
                slot.revealed_items.append(name_id)

    def _apply_item_lost(
        self,
        event: Mapping[str, Any],
        *,
        player_species: set[str],
    ) -> None:
        slot = self._opponent_slot_for_event(event, player_species=player_species)
        if slot is None:
            return
        item_id = str(event.get("item") or to_id_str(str(event.get("item_name") or "")))
        self._consume_held_item(slot, item_id)

    @staticmethod
    def _new_slot(species: str, label: str) -> OpponentSlot:
        return OpponentSlot(
            species=species,
            label=label,
            species_candidates=public_form_alternatives(species),
        )

    def _remember_mega(self, slot: OpponentSlot) -> None:
        if not slot.mega:
            return
        key = roster_species_key(slot.species) or slot.species
        if not key:
            return
        self._mega_memory[key] = {
            "current_species": slot.current_species,
            "label": slot.label,
            "item": slot.item,
            "item_absent": slot.item_absent,
            "revealed_items": list(slot.revealed_items),
            "revealed_moves": list(slot.revealed_moves),
            "ability": slot.ability,
        }

    def _slot_from_memory(self, species: str, label: str) -> OpponentSlot:
        """A switch-in keeps its mega forme. Boosts and volatiles do not."""

        slot = self._new_slot(species, label)
        remembered_form = self._form_memory.get(public_form_base(species))
        if remembered_form in slot.species_candidates:
            slot.species = remembered_form
            slot.species_candidates = ()
        key = roster_species_key(species) or species
        memory = self._mega_memory.get(key)
        if not memory:
            return slot
        slot.mega = True
        current = str(memory.get("current_species") or "")
        if current:
            slot.current_species = current
        remembered_label = str(memory.get("label") or "")
        if remembered_label:
            slot.label = remembered_label
        slot.item = str(memory.get("item") or "")
        slot.item_absent = bool(memory.get("item_absent"))
        slot.revealed_items = list(memory.get("revealed_items") or [])
        slot.revealed_moves = list(memory.get("revealed_moves") or [])
        slot.ability = str(memory.get("ability") or "")
        return slot

    def _replace_slot(self, label: str, species: str, display: str) -> None:
        previous = self.slots.get(label)
        if previous is not None:
            self._remember_mega(previous)
            self._remember_form(previous)
        self.slots[label] = self._slot_from_memory(species, display)

    def _remember_form(self, slot: OpponentSlot) -> None:
        base = public_form_base(slot.species)
        if (
            not slot.species_candidates
            and slot.species in public_form_alternatives(base)
        ):
            self._form_memory[base] = slot.species

    def _apply_effectiveness(self, raw_text: str) -> None:
        move, self._pending_player_move = self._pending_player_move, ""
        if self.format_id != REGULATION.singles_format or not move:
            return
        slot = self.slots.get("A")
        if slot is None or len(slot.species_candidates) < 2:
            return
        text = plain_text(raw_text).lower()
        grade = "resisted" if "not very effective" in text else "neutral" if "effective" in text and "super" not in text else ""
        resolved = resolve_public_form_from_effectiveness(
            slot.species, move=move, effectiveness=grade,
        )
        if resolved:
            slot.species = resolved
            slot.species_candidates = ()

    def _apply_move(
        self,
        event: Mapping[str, Any],
        *,
        player_species: set[str],
    ) -> None:
        slot = self._opponent_slot_for_event(event, player_species=player_species)
        if slot is None:
            return
        move_id = to_id_str(str(event.get("move") or event.get("move_name") or ""))
        if move_id and move_id not in slot.revealed_moves:
            slot.revealed_moves.append(move_id)
        self._resolve_slot_form(slot)

    @staticmethod
    def _resolve_slot_form(slot: OpponentSlot) -> None:
        if not slot.species_candidates:
            return
        resolved = resolve_public_form(
            slot.species,
            ability=slot.ability,
            moves=slot.revealed_moves,
        )
        if not resolved or resolved not in slot.species_candidates:
            return
        slot.species = resolved
        # These alternatives exist precisely because Champions keeps the same
        # public label for multiple forms (for example both Indeedee sexes).
        # Promote the canonical species used by stats/meta matching, but retain
        # the label actually observed on screen.
        slot.species_candidates = ()

    def _consume_held_item(self, slot: OpponentSlot, item_id: str) -> None:
        """Terrain seeds and Knock Off remove the item; Unburden can then fire."""

        token = to_id_str(item_id)
        if token and token not in slot.revealed_items:
            slot.revealed_items.append(token)
        slot.item = ""
        slot.item_absent = True
        ability = to_id_str(slot.ability)
        if ability and ability != "unburden":
            return
        if not ability and not species_can_unburden(slot.species):
            return
        if not ability:
            slot.ability = "unburden"
        if "unburden" not in slot.volatiles:
            slot.volatiles.append("unburden")

    def _opponent_slot_for_event(
        self,
        event: Mapping[str, Any],
        *,
        player_species: set[str],
    ) -> OpponentSlot | None:
        species = self._event_species(event)
        if species is None:
            return None
        player_keys = {public_form_base(roster_species_key(item)) for item in player_species if item}
        species_key = public_form_base(roster_species_key(species))
        if event.get("is_opponent") is not True and species_key in player_keys:
            return None
        label = self._unique_slot_for_species(species)
        if label is None:
            return None
        return self.slots.get(label)

    def _event_species(self, event: Mapping[str, Any]) -> str | None:
        for key in ("target_name", "user_name", "holder_name", "target", "user", "holder"):
            resolved = public_species(event.get(key) if isinstance(event.get(key), str) else None)
            if resolved:
                return resolved[0]
        return None

    def _unique_slot_for_species(self, species: str) -> str | None:
        key = public_form_base(roster_species_key(species))
        matches = [
            label for label, slot in self.slots.items()
            if slot is not None and key in {
                public_form_base(roster_species_key(slot.species)),
                public_form_base(roster_species_key(slot.current_species or "")),
            }
        ]
        return matches[0] if len(matches) == 1 else None

    def _unique_entry_slot(self, species: str) -> str | None:
        existing = self._unique_slot_for_species(species)
        if existing is not None:
            slot = self.slots[existing]
            if slot is not None and not slot.pending_leave and not slot.fainted:
                return existing
        vacant = [
            label for label in self.active_labels
            if self._slot_accepts_replacement(label)
        ]
        if len(vacant) == 1:
            return vacant[0]
        # After a known field, sequential singles fill A then B. That matches
        # "X and Y" order when both faint or a faint and a switch overlap.
        # A lone send-out before any lead stays unresolved.
        if len(vacant) == 2 and self._established:
            return vacant[0]
        return None

    def _slot_accepts_replacement(self, label: str) -> bool:
        slot = self.slots.get(label)
        if slot is None:
            return True
        return bool(slot.pending_leave or slot.fainted)
