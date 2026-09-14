"""Persistent battle memory updated from CV perception."""

from __future__ import annotations

import copy
import difflib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from poke_env.data import to_id_str

from src.core.data.log_tracker import BattleLogState
from src.core.data.perspective import (
    MonPerspective,
    apply_reveal_move,
    move_vocab_id,
)
from src.core.data.roster_profile import roster_species_key
from src.cv_bridge.action_executor import BattleFormat
from src.cv_bridge.perception_belief import PerceptionBeliefState
from src.cv_bridge.control_faults import MaskConstructionError
from src.cv_bridge.event_identity import canonicalize_event_side

PlayerSide = Literal["p1", "p2"]

_SLOT_MAP_DOUBLES: dict[str, tuple[str, str]] = {
    "player_slot_a": ("p1", "a"),
    "player_slot_b": ("p1", "b"),
    "opp_slot_a": ("p2", "a"),
    "opp_slot_b": ("p2", "b"),
}

_SLOT_MAP_SINGLES: dict[str, tuple[str, str]] = {
    "player_slot_a": ("p1", "a"),
    "opp_slot_a": ("p2", "a"),
}


# Items that lock a mon into the first move it uses until it switches out.
_CHOICE_ITEMS = frozenset({"choiceband", "choicespecs", "choicescarf"})

# Single-target protect-family moves whose consecutive use raises the in-game
# fail chance (encoded as protect_counter). Used so the model sees its own
# Protect streak live and stops spamming it.
_PROTECT_MOVES = frozenset(
    {
        "protect",
        "detect",
        "kingsshield",
        "spikyshield",
        "banefulbunker",
        "obstruct",
        "silktrap",
        "burningbulwark",
        "maxguard",
    }
)


def _slot_id(side: str, pos: str) -> str:
    return f"{side}{pos}"


def _hp_from_slot_data(data: dict[str, Any]) -> tuple[int, int]:
    hp = int(data.get("hp") or 0)
    max_hp = int(data.get("max_hp") or 0)
    pct = data.get("hp_percent")
    if max_hp <= 0 and pct is not None:
        max_hp = 100
        hp = int(round(float(pct)))
    if max_hp <= 0 and hp > 0:
        max_hp = hp
    return hp, max_hp


def _ocr_has_ally_hud(ocr: dict[str, Any]) -> bool:
    """True when at least one ally HP fraction is readable (real command HUD).

    Empty-field / between-wave frames are often mislabeled TURN_DECISION; their
    sprite crops are background noise and must not overwrite living actives.
    """
    for key in ("player_slot_a", "player_slot_b"):
        slot = ocr.get(key)
        if not isinstance(slot, dict):
            continue
        if slot.get("hp") is not None and int(slot.get("max_hp") or 0) > 0:
            return True
        text = str(slot.get("hp_text") or "")
        if "/" in text and any(ch.isdigit() for ch in text):
            return True
    return False


class LiveBattleTracker:
    """
    Match-scoped memory that accumulates partial CV observations into BattleLogState.

    A single frame cannot reveal bench species, boosts, or full move lists; this tracker
    merges repeated observations across turns.
    """

    def __init__(
        self,
        *,
        battle_format: BattleFormat = "doubles",
        player_side: PlayerSide = "p1",
    ):
        self.battle_format = battle_format
        self.player_side: PlayerSide = player_side
        self.opponent_side: PlayerSide = "p2" if player_side == "p1" else "p1"
        self.state = BattleLogState()
        self.last_ui_state: str = "UNKNOWN"
        self.perception_belief = PerceptionBeliefState()
        self.last_mask_fault: dict[str, Any] | None = None
        self._team_index: dict[str, int] = {}
        self._history: list[np.ndarray] = []
        self.ally_species: list[str] = []
        self.enemy_species: list[str] = []
        # Our brought lineup (set at preview) so unseen bench mons are switch-legal.
        self.brought_ally: list[str] = []
        # Per-(side, species) last-known mon, so a mon that switches out keeps its
        # HP / status / revealed moves for the bench tokens and switch mask.
        self._mon_memory: dict[str, MonPerspective] = {}
        # Our full known team (species -> {moves, ability, item, max_hp, mega}) read
        # from the in-game team view. Lets us fill our actives' move lists (so the
        # legal-move mask isn't empty) and model the full bench before mons are seen.
        self._known_team: dict[str, dict[str, Any]] = {}
        self.known_team_species: list[str] = []
        # Choice-item lock per active slot suffix ("a"/"b"): the move the mon used
        # while staying in, plus the species it belongs to (so the lock drops on a
        # switch). Move legality is restricted to this move until the mon leaves.
        self._choice_lock_move: dict[str, str] = {}
        self._choice_lock_species: dict[str, str] = {}
        # Per active slot suffix: (species_key, consecutive Protect-family uses).
        self._protect_streak: dict[str, tuple[str | None, int]] = {}
        # Recent protect move lines awaiting success/failure resolution (slot ids).
        self._pending_protect_slots: list[str] = []
        # Switch commands can be followed by a forced replacement before the next
        # command HUD confirms the new board. Treat the commanded incomer as active
        # in that window so the party picker cannot select it again.
        self._pending_commanded_switches: dict[str, str] = {}
        # A pivot move's switch-out subtitle arrives before its replacement prompt.
        # Keep that outgoing mon unavailable until the next authoritative HUD even
        # though the log transition has already marked its slot inactive.
        self._pending_switch_out_species: set[str] = set()
        # A withdrawal subtitle may be visible while the replacement subtitle is
        # missed.  Require two consecutive compatible HUD reads before changing
        # the physical slot identity; an explicit sent-out event remains enough.
        self._pending_replacement_slots: dict[str, str] = {}
        self._pending_replacement_candidates: dict[str, tuple[str, int]] = {}
        # True once we've observed a full living active side (1 singles / 2 doubles).
        # Used so an empty pre-battle board is not treated as a forced replacement.
        self._seen_full_side: bool = False
        # Opponent just used Taunt; wait for "fell for the taunt" / "can't use … after
        # the taunt" before the next decision so status moves are masked correctly.
        self.taunt_resolution_pending: bool = False
        # A compact opponent HUD can omit a bar for one or more frames while the
        # sprite is still alive.  Keep a small per-slot debounce so a missing bar
        # cannot erase a living identity; explicit faint/send-out events remain
        # authoritative and bypass this guard.
        self._missing_hud_frames: dict[str, int] = {}
        # Once a send-out/log establishes the occupant of a physical slot, a
        # weak sprite/name read must not silently rename it.  The mapping is
        # battle-scoped and is deliberately updated only by authoritative
        # send-out events (or a caller-marked strong HUD read).
        self._authoritative_active: dict[str, str] = {}

    def reset(self) -> None:
        self.state = BattleLogState()
        self.last_ui_state = "UNKNOWN"
        self.perception_belief.clear()
        self.last_mask_fault = None
        self._team_index.clear()
        self._history.clear()
        self.ally_species.clear()
        self.enemy_species.clear()
        self.brought_ally.clear()
        self._mon_memory.clear()
        self._choice_lock_move.clear()
        self._seen_full_side = False
        self._choice_lock_species.clear()
        self._protect_streak.clear()
        self._pending_protect_slots.clear()
        self._pending_commanded_switches.clear()
        self._pending_switch_out_species.clear()
        self._pending_replacement_slots.clear()
        self._pending_replacement_candidates.clear()
        self.taunt_resolution_pending = False
        self._missing_hud_frames.clear()
        self._authoritative_active.clear()
        if self._known_team:
            self._seed_known_team()

    def record_team_preview(self, ally_team: list[str], enemy_team: list[str]) -> None:
        """Store the 6 ally + 6 enemy species seen at team preview (Turn 0).

        Keeps full 6-length lists (placeholders included) for the preview model,
        and seeds the per-side rosters with the resolvable species.
        """
        self.ally_species = [to_id_str(s) for s in ally_team]
        self.enemy_species = [to_id_str(s) for s in enemy_team]
        for side, species_list in (
            (self.player_side, self.ally_species),
            (self.opponent_side, self.enemy_species),
        ):
            roster = self.state.team_roster.setdefault(side, [])
            for species in species_list:
                if species and species != "unknown" and roster_species_key(species) not in {
                    roster_species_key(existing) for existing in roster
                }:
                    roster.append(species)

    def record_brought_ally(self, brought_species: list[str]) -> None:
        """Record our brought lineup (Bring-3 singles / Bring-4 doubles) from preview.

        Seeds bench memory so a not-yet-seen bench mon is encoded as a healthy,
        switch-legal candidate -- matching the replay/eval view, which knows the
        full brought team from turn 1 -- and restricts ``brought_species`` (used by
        the switch mask) to exactly the mons we actually brought.
        """
        self.brought_ally = [
            to_id_str(s) for s in brought_species if s and to_id_str(s) != "unknown"
        ]
        roster = self.state.team_roster.setdefault(self.player_side, [])
        brought_set = self.state.brought_species.setdefault(self.player_side, set())
        # Preview reads may be reconciled after the first complete 4/4 badge
        # permutation.  The brought set is the exact selected subset, not an
        # accumulator: remove the provisional roster before seeding the final
        # one so stale slots cannot leak into switch masks or bench features.
        brought_set.clear()
        for species in self.brought_ally:
            if species not in roster:
                roster.append(species)
            brought_set.add(roster_species_key(species))
            key = self._mem_key(self.player_side, species)
            if key not in self._mon_memory:
                profile = self._known_team.get(roster_species_key(species))
                self._mon_memory[key] = self._mon_from_profile(species, profile)
        self._seed_lead_actives()

    def _seed_lead_actives(self) -> None:
        """Place our chosen leads on the field before any (noisy) sprite read.

        The first picks in team-preview selection order are our leads (2 for
        doubles, 1 for singles). Seeding them as active from turn 1 means the
        switch mask already excludes them (so we never offer to switch in an
        already-active mon) and their movesets are available immediately.
        """
        n_leads = 2 if self.battle_format == "doubles" else 1
        for pos, species in zip(("a", "b"), self.brought_ally[:n_leads]):
            slot = _slot_id(self.player_side, pos)
            profile = self._known_team.get(roster_species_key(species))
            mon = self._mon_from_profile(species, profile)
            mon.slot = slot
            mon.active = True
            self.state.active[slot] = species
            self.state.mons[slot] = mon

    def _species_by_max_hp(self, max_hp: int) -> str | None:
        """Identify one of our known mons by its (unique) max HP."""
        if max_hp <= 0:
            return None
        matches = [
            sp
            for sp in self.known_team_species
            if int((self._known_team.get(roster_species_key(sp)) or {}).get("max_hp") or 0) == max_hp
        ]
        return matches[0] if len(matches) == 1 else None

    def record_party_readout(self, rows: list[dict[str, Any]]) -> None:
        """Sync our bench HP + faint state from the party (force-switch) screen.

        Each row's max HP uniquely identifies one of our known mons, so we can
        persist which mons have fainted -- the switch mask must exclude them, and
        a fainted active that's been replaced otherwise lingers in bench memory as
        a (wrongly) switch-legal candidate.
        """
        if not rows:
            return
        for row in rows:
            try:
                mx = int(row.get("max_hp") or 0)
                hp = int(row.get("hp") or 0)
            except (TypeError, ValueError):
                continue
            species = self._species_by_max_hp(mx)
            if not species:
                continue
            fainted = hp <= 0
            key = self._mem_key(self.player_side, species)
            mem = self._mon_memory.get(key)
            if mem is None:
                profile = self._known_team.get(roster_species_key(species))
                mem = self._mon_from_profile(species, profile)
            mem.hp = hp
            mem.max_hp = mx
            mem.fainted = fainted
            if fainted:
                mem.focus_sash_survived = False
            mem.seen = True
            self._mon_memory[key] = mem
            for slot, mon in self.state.mons.items():
                if slot.startswith(self.player_side) and roster_species_key(
                    mon.species
                ) == roster_species_key(species):
                    mon.hp = hp
                    mon.max_hp = mx
                    mon.fainted = fainted
                    if fainted:
                        mon.focus_sash_survived = False
                        mon.active = False
                        self.state.active.pop(slot, None)

    def sync_party_screen(
        self,
        rows: list[dict[str, Any]],
        row_species: dict[int, str] | None = None,
    ) -> bool:
        """Sync faints from the party / force-switch screen; return needs_force_switch.

        Uses max-HP identity when available, and per-row sprite species as a
        fallback (party list reorders). Marks matching actives fainted/inactive so
        ``needs_force_switch`` is accurate even when the battle-log faint line was
        missed.
        """
        self.record_party_readout(rows)
        if row_species:
            hp_by_row = {
                int(r["slot"]): int(r.get("hp") or 0)
                for r in rows
                if r.get("slot") is not None
            }
            for row, species in row_species.items():
                if not species or to_id_str(species) == "unknown":
                    continue
                if hp_by_row.get(int(row), 1) > 0:
                    continue
                key = roster_species_key(species)
                mem_key = self._mem_key(self.player_side, species)
                mem = self._mon_memory.get(mem_key)
                if mem is None:
                    profile = self._known_team.get(key)
                    mem = self._mon_from_profile(to_id_str(species), profile)
                mem.hp = 0
                mem.fainted = True
                mem.focus_sash_survived = False
                mem.seen = True
                self._mon_memory[mem_key] = mem
                for slot, mon in self.state.mons.items():
                    if not slot.startswith(self.player_side):
                        continue
                    if mon.species and roster_species_key(mon.species) == key:
                        mon.hp = 0
                        mon.fainted = True
                        mon.focus_sash_survived = False
                        mon.active = False
                        self.state.active.pop(slot, None)
        return self.needs_force_switch()

    def load_player_team_file(self, path: str | Path) -> None:
        """Load our known team profile (JSON) and seed the tracker from it."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.load_player_team(data)

    def load_player_team(self, profile: dict[str, Any]) -> None:
        """Register our full team so our actives carry moves and the bench is modeled.

        ``profile`` is the team-view JSON: ``{"pokemon": [{species, ability, item,
        moves, max_hp, mega}, ...]}``. All names are normalized to poke-env ids so
        they line up with the CV sprite matcher and the BC encoder / mask.
        """
        self._known_team = {}
        self.known_team_species = []
        for entry in profile.get("pokemon", []):
            species = to_id_str(str(entry.get("species") or ""))
            if not species or species == "unknown":
                continue
            key = roster_species_key(species)
            self._known_team[key] = {
                "species": species,
                "ability": to_id_str(str(entry.get("ability") or "")),
                "item": to_id_str(str(entry.get("item") or "")),
                "moves": [to_id_str(str(m)) for m in entry.get("moves", []) if str(m).strip()],
                "max_hp": int(entry.get("max_hp") or 0),
                "mega": bool(entry.get("mega", False)),
            }
            self.known_team_species.append(species)
        self._seed_known_team()

    def _seed_known_team(self) -> None:
        """Populate the player roster + bench memory from the known team."""
        if not self.known_team_species:
            return
        roster = self.state.team_roster.setdefault(self.player_side, [])
        for species in self.known_team_species:
            if species not in roster:
                roster.append(species)
            key = self._mem_key(self.player_side, species)
            profile = self._known_team.get(roster_species_key(species))
            # Don't clobber a richer in-battle memory (HP/boosts seen live).
            if key not in self._mon_memory or not self._mon_memory[key].seen:
                self._mon_memory[key] = self._mon_from_profile(species, profile)

    def _mon_from_profile(
        self, species: str, profile: dict[str, Any] | None
    ) -> MonPerspective:
        max_hp = int(profile.get("max_hp") or 0) if profile else 0
        if max_hp <= 0:
            max_hp = 100
        mon = MonPerspective(
            species=species, hp=max_hp, max_hp=max_hp, seen=False, active=False
        )
        if profile:
            mon.moves = list(profile.get("moves", []))
            if profile.get("ability"):
                mon.ability = profile["ability"]
                mon.ability_revealed = True
            if profile.get("item"):
                mon.item = profile["item"]
                mon.item_revealed = True
            mon.can_mega = bool(
                profile.get("mega", False)
                and not self.state.team_mega_used.get(self.player_side, False)
            )
        return mon

    def _apply_known_profile(self, mon: MonPerspective) -> None:
        """Fill an observed active with our known moves / ability / item / max HP.

        Perception can't read our move list off the battle HUD, so without this the
        legal-move mask is empty and the policy is forced to ``pass``.
        """
        profile = self._known_team.get(roster_species_key(mon.species))
        if not profile:
            return
        if profile.get("moves"):
            mon.moves = list(profile["moves"])
            self._refresh_move_disabled(mon)
        if profile.get("ability"):
            mon.ability = profile["ability"]
            mon.ability_revealed = True
        if profile.get("item") and not (mon.item_revealed and not mon.item):
            mon.item = profile["item"]
            mon.item_revealed = True
        known_max = int(profile.get("max_hp") or 0)
        if known_max > 0:
            mon.max_hp = known_max
            if mon.hp <= 0 and not mon.fainted:
                mon.hp = known_max
            mon.hp = min(mon.hp, known_max)
        if profile.get("mega") and not mon.mega and not mon.terastallized:
            mon.can_mega = not self.state.team_mega_used.get(
                self.player_side, False
            )

    def end_turn(self) -> None:
        """Mirror training ``log_tracker._end_turn`` at each new decision point.

        Call only **after** ``update_turn`` / perception has latched the current
        actives (including switch-ins). If this runs first, outgoing mons get
        incremented and incomers are reset to ``turns_active=0`` on detection.
        """
        self._decay_side_conditions()
        for mon in self.state.mons.values():
            if not mon.active or mon.fainted:
                continue
            mon.turns_active += 1
            if mon._turn_protect_success:
                mon.protect_counter += 1
            if mon._turn_move_id:
                mon.last_move_id = mon._turn_move_id
            mon._turn_move_id = 0
            mon._turn_protect_success = False

    def _decay_side_conditions(self) -> None:
        f = self.state.field
        for attr in (
            "tailwind_p1",
            "tailwind_p2",
            "reflect_p1",
            "reflect_p2",
            "light_screen_p1",
            "light_screen_p2",
            "aurora_veil_p1",
            "aurora_veil_p2",
            "safeguard_p1",
            "safeguard_p2",
        ):
            val = getattr(f, attr, 0)
            if val > 0:
                setattr(f, attr, val - 1)

    def _reset_volatiles_on_switch_in(
        self, mon: MonPerspective, slot: str, side: str, species: str
    ) -> None:
        """Reset slot-volatile state when a new species switches into ``slot``.

        The live tracker reuses one ``MonPerspective`` per slot, so without this a
        new mon inherits the previous occupant's boosts / Protect streak / last move
        / gimmick flags -- diverging from the training tracker, which resets these on
        switch-in (``_reset_temporal_on_switch_in`` + a fresh mon's empty boosts).
        Persistent identity (status, revealed moves/ability/item) is restored from
        per-species memory when we've seen this mon before; HP and our known move
        profile are (re)applied by the caller right after.
        """
        mon.boosts = {}
        mon.turns_active = 0
        mon.protect_counter = 0
        mon.last_move_id = 0
        mon._turn_move_id = 0
        mon._turn_protect_success = False
        mon.mega = False
        mon.terastallized = False
        mon.can_mega = False
        mon.transformed_species = ""
        mon.focus_sash_survived = False
        mon.volatiles = set()
        mon.move_disabled = []
        # Identity-bound data must not leak from the outgoing slot occupant.
        # Restore it from per-species memory (or our known profile) below.
        mon.moves = []
        mon.ability = ""
        mon.ability_revealed = False
        mon.item = ""
        mon.item_revealed = False

        mem = self._mon_memory.get(self._mem_key(side, species))
        mon.status = mem.status if mem is not None else ""
        if mem is not None:
            if mem.moves and not mon.moves:
                mon.moves = list(mem.moves)
            if mem.ability_revealed and not mon.ability_revealed:
                mon.ability = mem.ability
                mon.ability_revealed = True
            if mem.item_revealed and not mon.item_revealed:
                mon.item = mem.item
                mon.item_revealed = True

        # Drop our own per-slot Protect-streak / Choice-lock bookkeeping for the
        # departed mon so the incomer starts clean (mirrors training's reset).
        if side == self.player_side:
            suffix = slot[len(side):]
            self._protect_streak.pop(suffix, None)
            self._choice_lock_move.pop(suffix, None)
            self._choice_lock_species.pop(suffix, None)

    def _reconcile_active_species(self, species: str) -> str | None:
        """Snap a player-side perception read to an eligible ally (closed set).

        Once team preview has selected a lineup, our own actives must be one of
        those brought Pokemon -- not merely any member of the configured six. A
        noisy icon read that resembles an unbrought teammate must therefore be
        rejected; otherwise it pollutes ``brought_species`` and can make a greyed
        party row look switch-legal. Before preview selection (for example in a
        passive/manual run), fall back to the full known team.
        """
        if not species or species == "unknown":
            return None
        if not self.known_team_species:
            return species
        key = roster_species_key(species)
        eligible = list(self.brought_ally) or list(self.known_team_species)
        known_keys = {roster_species_key(s): s for s in eligible}
        if key in known_keys:
            return known_keys[key]
        import difflib

        match = difflib.get_close_matches(key, list(known_keys), n=1, cutoff=0.6)
        return known_keys[match[0]] if match else None

    def reconcile_preview_species(self, parsed: list[str]) -> list[str]:
        """Repair a CV-parsed preview lineup using our known 6 (by elimination).

        Sprite/OCR misreads at preview often yield ``"unknown"`` slots. Since the
        preview shows exactly our known team, any unresolved slot must be one of the
        missing known species, so we fill it in. Slot *order* is preserved so the
        returned list still indexes the on-screen roster_slot tap positions.
        """
        if not self.known_team_species:
            return list(parsed)
        known = list(self.known_team_species)
        known_keys = [roster_species_key(s) for s in known]
        resolved: list[str | None] = []
        used: set[str] = set()
        for sp in parsed:
            key = roster_species_key(sp) if sp and to_id_str(sp) != "unknown" else ""
            if key and key in known_keys and key not in used:
                resolved.append(known[known_keys.index(key)])
                used.add(key)
            else:
                resolved.append(None)
        missing = [known[i] for i, key in enumerate(known_keys) if key not in used]
        out: list[str] = []
        mi = 0
        for i, value in enumerate(resolved):
            if value is not None:
                out.append(value)
            elif mi < len(missing):
                out.append(missing[mi])
                mi += 1
            else:
                out.append(parsed[i] if i < len(parsed) else "unknown")
        return out

    def _mem_key(self, side: str, species: str) -> str:
        return f"{side}:{roster_species_key(species)}"

    def _remember_actives(self) -> None:
        """Persist each active (or just-fainted) mon by species so bench memory
        survives switches. Fainted mons must be remembered too, otherwise a mon that
        faints and is immediately replaced reverts to its stale last-alive snapshot
        and shows up as a (wrongly) switch-legal bench candidate."""
        for slot, mon in self.state.mons.items():
            if mon.species and (mon.active or mon.fainted):
                self._mon_memory[self._mem_key(slot[:2], mon.species)] = copy.deepcopy(mon)

    def _slot_map(self) -> dict[str, tuple[str, str]]:
        if self.battle_format == "singles":
            return _SLOT_MAP_SINGLES
        return _SLOT_MAP_DOUBLES

    def _remap_side(self, logical_side: str) -> str:
        if logical_side == "p1":
            return self.player_side
        return self.opponent_side

    def _ensure_mon(self, slot: str) -> MonPerspective:
        if slot not in self.state.mons:
            self.state.mons[slot] = MonPerspective(slot=slot)
        return self.state.mons[slot]

    @staticmethod
    def _strong_positive_hud(slot_data: dict[str, Any]) -> bool:
        """Return whether a positive HP read is strong enough to reopen a faint.

        Ordinary positive bars are deliberately insufficient: stale opponent
        sprites can be paired with a healthy-looking bar after a replacement.
        Perception may explicitly mark a positively identified active with
        ``strong_positive_hud``; otherwise require the high-confidence sprite,
        HP bar, and OCR readings produced by :class:`PerceptionModule`.
        """
        if bool(slot_data.get("strong_positive_hud")):
            return True
        try:
            species_confidence = float(slot_data.get("species_confidence") or 0.0)
            hp_confidence = float(slot_data.get("hp_confidence") or 0.0)
            margin = slot_data.get("species_margin")
            margin_ok = margin is None or float(margin or 0.0) >= 0.15
        except (TypeError, ValueError):
            return False
        return bool(
            slot_data.get("hp_bar_present") is True
            and str(slot_data.get("species_id") or "").strip()
            and species_confidence >= 0.90
            and hp_confidence >= 0.80
            and margin_ok
            and (slot_data.get("hp") is not None or slot_data.get("hp_percent") is not None)
        )

    def pending_replacement_for(self, slot: str, observed_species: str | None = None) -> bool:
        """Return whether an observed identity is awaiting replacement confirmation.

        This is intentionally a small public hook for the CV loop.  While a slot
        is pending, a board read of the old withdrawn identity is harmless; a
        different read is provisional until the tracker has seen it twice.
        """
        old = self._pending_replacement_slots.get(str(slot))
        if not old:
            return False
        if observed_species is None:
            return True
        return roster_species_key(observed_species) != roster_species_key(old)

    def _observe_pending_replacement(
        self, slot: str, species: str
    ) -> bool:
        """Count compatible HUD reads and return true once identity is confirmed."""
        old = self._pending_replacement_slots.get(slot)
        if not old:
            return True
        if roster_species_key(species) == roster_species_key(old):
            return False
        key = roster_species_key(species)
        previous, count = self._pending_replacement_candidates.get(slot, ("", 0))
        count = count + 1 if previous == key else 1
        self._pending_replacement_candidates[slot] = (key, count)
        if count < 2:
            return False
        self._pending_replacement_slots.pop(slot, None)
        self._pending_replacement_candidates.pop(slot, None)
        return True

    def confirm_reconciled_identity(self, slot: str, species: str) -> None:
        """Accept an identity authorized by the command-HUD reconciler.

        The ensuing perception update owns HP and switch memory; this only
        resolves the old subtitle/pending identity authority.
        """
        self._authoritative_active[slot] = species
        self._pending_replacement_slots.pop(slot, None)
        self._pending_replacement_candidates.pop(slot, None)

    def _assign_team_index(self, slot: str, species: str) -> None:
        if species and species not in self._team_index:
            self._team_index[species] = len(self._team_index)
        if species in self._team_index:
            self.state.mons[slot].team_index = self._team_index[species]

    def update_from_perception(self, perception: dict[str, Any]) -> BattleLogState:
        """
        Merge a perception payload into internal state.

        Accepts either a full PerceptionResult-like dict or the nested ``ocr`` field.
        """
        ui_state = str(perception.get("state", self.last_ui_state))
        self.last_ui_state = ui_state

        if ui_state == "RESULTS":
            self.state.finished = True

        ocr = perception.get("ocr")
        if not isinstance(ocr, dict):
            ocr = perception

        fmt_hint = perception.get("battle_format")
        if fmt_hint in ("singles", "doubles"):
            self.battle_format = fmt_hint

        # Refuse species/HP updates on frames without ally HP bars (empty field,
        # between-wave, or animation mislabeled as TURN_DECISION).
        hud_ok = _ocr_has_ally_hud(ocr)
        if not hud_ok and ui_state == "TURN_DECISION":
            return self.state

        for ocr_key, (logical_side, pos) in self._slot_map().items():
            slot_data = ocr.get(ocr_key)
            if not isinstance(slot_data, dict):
                continue

            side = self._remap_side(logical_side)
            slot = _slot_id(side, pos)
            self.perception_belief.update(slot, slot_data)
            mon = self._ensure_mon(slot)
            prev_species = mon.species  # occupant before this read (switch detection)

            # No HP bar on a real command HUD ⇒ slot is empty (fainted and not yet
            # replaced, or never filled). Clear active without inventing a species.
            if hud_ok and slot_data.get("hp_bar_present") is False:
                # Focus Sash is an explicit survival signal.  A brief empty/stale
                # bar immediately after that subtitle must not turn the survivor
                # into a faint; an explicit faint log or send-out remains
                # authoritative.
                if mon.focus_sash_survived:
                    continue
                # Opponent compact-HUD frames occasionally omit the HP bar while
                # retaining a living sprite.  Do not turn that transient absence
                # into a faint unless the read is explicitly zero/identified or
                # persists for two consecutive command-HUD observations.
                if side == self.opponent_side:
                    hp_value, max_value = _hp_from_slot_data(slot_data)
                    identified = bool(
                        str(slot_data.get("species_id") or "").strip()
                        or str(slot_data.get("name") or "").strip()
                    )
                    explicit_zero = max_value > 0 and hp_value <= 0
                    if not identified and not explicit_zero:
                        missing = self._missing_hud_frames.get(slot, 0) + 1
                        self._missing_hud_frames[slot] = missing
                        if missing < 2:
                            continue
                self._missing_hud_frames.pop(slot, None)
                if mon.active or mon.species:
                    mon.active = False
                    mon.fainted = True
                    mon.hp = 0
                    self.state.active.pop(slot, None)
                    if mon.species:
                        self._mon_memory[self._mem_key(side, mon.species)] = copy.deepcopy(mon)
                continue

            # Identify the on-field mon by its sprite/icon (CNN match -- nickname-proof)
            # first; the nameplate is only a fallback because trainers can nickname
            # their Pokemon, so the plate text may not be the species at all.
            sprite_id = to_id_str(str(slot_data.get("species_id") or "").strip())
            if sprite_id == "unknown":
                sprite_id = ""
            name_id = to_id_str(str(slot_data.get("name") or "").strip())
            if name_id == "unknown":
                name_id = ""
            species = sprite_id or name_id
            if species and side == self.player_side:
                # Our actives are always one of our known 6; snap noisy reads and
                # drop reads matching nothing so an "unknown"/foreign misread never
                # overwrites a good active or breaks the on-field switch mask.
                species = self._reconcile_active_species(species) or ""

            hp, max_hp = _hp_from_slot_data(slot_data)
            strong_positive_hud = self._strong_positive_hud(slot_data)
            profile_replacement_confirmed = False
            if species and slot.startswith(self.player_side) and max_hp > 0:
                profile = self._known_team.get(roster_species_key(species)) or {}
                profile_max_hp = int(profile.get("max_hp") or 0)
                # Our own profile carries exact max HP, so a matching replacement
                # HUD is already corroborated even when the replacement subtitle
                # was missed.  Opponent slots still require the two-read debounce.
                profile_replacement_confirmed = profile_max_hp > 0 and max_hp == profile_max_hp
            if (
                species
                and slot in self._pending_replacement_slots
                and roster_species_key(species)
                != roster_species_key(self._pending_replacement_slots[slot])
                and not profile_replacement_confirmed
                # In production our side always has a loaded team contract,
                # so an own-side replacement can be checked against its exact
                # profile HP.  Keep legacy/unit-test trackers without a team
                # contract permissive: their explicit own switch event is the
                # only available corroboration.
                and not (slot.startswith(self.player_side) and not self.known_team_species)
                and not self._observe_pending_replacement(slot, species)
            ):
                # Keep the withdrawn identity in memory, but do not let one
                # transitional sprite rename the physical slot.  The CV loop can
                # treat this as pending evidence and wait for the next board read.
                species = ""
            elif profile_replacement_confirmed and slot in self._pending_replacement_slots:
                self._pending_replacement_slots.pop(slot, None)
                self._pending_replacement_candidates.pop(slot, None)
            elif (
                species
                and slot.startswith(self.player_side)
                and not self.known_team_species
                and slot in self._pending_replacement_slots
            ):
                # Contract-free legacy/unit-test trackers have no profile HP to
                # corroborate an own replacement. Their explicit switch event is
                # the available evidence, so consume the pending latch once the
                # new species is accepted.
                self._pending_replacement_slots.pop(slot, None)
                self._pending_replacement_candidates.pop(slot, None)
            if species and not self._accept_species_read(
                mon,
                species,
                side=side,
                slot_data=slot_data,
                hp=hp,
                max_hp=max_hp,
                from_sprite=bool(sprite_id),
                allow_faint_revival=strong_positive_hud,
            ):
                species = ""

            # A strong, positive HUD read is the one perception path allowed to
            # establish a new identity without a parsed send-out line.  Ordinary
            # sprite OCR remains observational and cannot overwrite an
            # authoritative slot identity.
            if species and strong_positive_hud:
                self._authoritative_active[slot] = species

            if species:
                self._missing_hud_frames.pop(slot, None)
                # A different species now occupies this slot -> a switch happened.
                # Match the training tracker: wipe the volatile state that belonged
                # to the mon that left (boosts/turns/protect/last-move/gimmick) and
                # restore the incomer's persistent memory. Compare by roster key so a
                # Mega evolution (same base species) is NOT treated as a switch.
                if (
                    prev_species
                    and roster_species_key(prev_species) != roster_species_key(species)
                ):
                    self._reset_volatiles_on_switch_in(mon, slot, side, species)
                # If a sent-out log line filled slots in the wrong left/right order,
                # a later sprite read of species S on this slot would duplicate S on
                # the partner slot. Swap the partner back to our previous occupant.
                if prev_species and roster_species_key(prev_species) != roster_species_key(
                    species
                ):
                    for other_slot, other_mon in self.state.mons.items():
                        if (
                            other_slot != slot
                            and other_slot.startswith(side)
                            and other_mon.species
                            and roster_species_key(other_mon.species)
                            == roster_species_key(species)
                        ):
                            # This is a left/right correction, not two independent
                            # species renames.  Clear the partner slot's identity-
                            # bound state before assigning our previous occupant;
                            # otherwise a switch-in popup observed before the first
                            # HUD (for example Incineroar's Intimidate) leaks onto
                            # the other lead when log order and HUD order disagree.
                            self._reset_volatiles_on_switch_in(
                                other_mon,
                                other_slot,
                                side,
                                prev_species,
                            )
                            other_mon.species = prev_species
                            self._assign_team_index(other_slot, prev_species)
                            self.state.active[other_slot] = prev_species
                            break
                mon.species = species
                mon.seen = True
                self._assign_team_index(slot, species)
                self.state.active[slot] = species
                mon.active = ui_state in {
                    "TURN_DECISION",
                    "MOVE_SELECTION",
                    "TARGET_SELECTION",
                    "ANIMATION",
                }
                brought = self.state.brought_species.setdefault(side, set())
                brought.add(roster_species_key(species))
                roster = self.state.team_roster.setdefault(side, [])
                if species not in roster:
                    roster.append(species)
                if side == self.player_side and ui_state == "TURN_DECISION":
                    self._pending_commanded_switches.pop(pos, None)

            if max_hp > 0:
                # Empty-slot noise often reads 0% with a rejected species id; do not
                # faint a living mon from an HP-only update in that case.
                if (
                    not species
                    and mon.species
                    and hp <= 0
                    and mon.hp > 0
                    and not mon.fainted
                ):
                    pass
                else:
                    self._apply_hp_read(
                        mon,
                        hp=hp,
                        max_hp=max_hp,
                        species=species or mon.species,
                        allow_faint_revival=strong_positive_hud,
                    )

            # Overlay our known team data (move list, ability, item, exact max HP)
            # onto our own actives so the legal-move mask isn't empty.
            if species and side == self.player_side:
                self._apply_known_profile(mon)

        preview = ocr.get("teampreview")
        if isinstance(preview, dict):
            required = int(preview.get("required") or 0)
            if required == 3:
                self.battle_format = "singles"
            elif required == 4:
                self.battle_format = "doubles"

        self._remember_actives()
        self._reconcile_active_identities()
        # Track whether we've ever had a full living side (for needs_force_switch).
        expected = 2 if self.battle_format == "doubles" else 1
        if self.living_active_count() >= expected:
            self._seen_full_side = True
        if hud_ok and ui_state == "TURN_DECISION":
            self._pending_switch_out_species.clear()
        return self.state

    def _reconcile_active_identities(self) -> None:
        """Enforce one monotonic identity per physical active slot.

        OCR and event subtitles are asynchronous: a stale icon can remain after
        a faint, while a replacement can arrive before its ``sent out`` line is
        recognized.  Reconcile the complete side after every perception merge so
        a fainted species cannot be resurrected in a second slot and stale
        ``state.active`` entries cannot keep ghost targets alive.
        """
        for side in (self.player_side, self.opponent_side):
            seen: dict[str, str] = {}
            for slot in (f"{side}a", f"{side}b"):
                mon = self.state.mons.get(slot)
                if mon is None:
                    self.state.active.pop(slot, None)
                    continue
                if mon.fainted or mon.hp <= 0 or not mon.active or not mon.species:
                    mon.active = False
                    self.state.active.pop(slot, None)
                    continue
                key = roster_species_key(mon.species)
                previous = seen.get(key)
                if previous is not None:
                    # Keep the first positively latched physical identity and
                    # clear a duplicate stale slot.  A later explicit sent-out
                    # event will assign the replacement to the vacated slot.
                    mon.active = False
                    self.state.active.pop(slot, None)
                    continue
                seen[key] = slot
                self.state.active[slot] = mon.species

    def _active_slots_for_side(self, side: str) -> list[str]:
        return [
            slot
            for slot, mon in self.state.mons.items()
            if slot.startswith(side) and mon.active and not mon.fainted and mon.hp > 0
        ]

    def living_active_count(self, side: str | None = None) -> int:
        """Number of living (active, non-fainted, hp>0) mons on ``side``."""
        side = side or self.player_side
        return sum(
            1
            for sl, mon in self.state.mons.items()
            if sl.startswith(side)
            and mon.active
            and not mon.fainted
            and mon.hp > 0
            and mon.species
        )

    def _has_legal_bench_replacement(self) -> bool:
        """True when a living benched mon can fill a missing active slot."""
        try:
            from src.doubles.data.log_action_mask import _legal_switch_indices
        except Exception:
            return False
        view = self._state_with_bench()
        return bool(_legal_switch_indices(view, self.player_side))

    def needs_force_switch(self) -> bool:
        """True when our side is missing an active and must send a replacement.

        The in-battle party / Battle Info screen looks identical for a *voluntary*
        Pokemon-menu open and a *forced* post-faint replacement. Callers must gate
        auto-replacement and the model ``force_switch`` flag on this, not on the
        party-screen UI alone — otherwise a voluntary switch leaves the party open,
        gets mislabeled FORCE_SWITCH, masks out all moves, and auto-taps Switch in.

        Endgame (sole survivor, no bench left) is *not* a force switch: the living
        mon commands normally while the empty/fainted partner slot passes.
        """
        expected = 2 if self.battle_format == "doubles" else 1
        living = self.living_active_count()
        if living >= expected:
            self._seen_full_side = True
            return False
        if not self._seen_full_side:
            return False
        return self._has_legal_bench_replacement()

    def active_species_keys(self, side: str | None = None) -> set[str]:
        """Roster keys effectively unavailable as switch targets on ``side``.

        Usually this is just the current board. For our side it also incorporates
        switch commands not yet confirmed by a command HUD and a pivoting mon that
        has left the board but cannot be selected as its own replacement.
        """
        side = side or self.player_side
        by_suffix: dict[str, str] = {}
        for slot, mon in self.state.mons.items():
            if not slot.startswith(side):
                continue
            if mon.active and not mon.fainted and mon.species:
                by_suffix[slot[len(side):]] = roster_species_key(mon.species)
        if side == self.player_side:
            for suffix, target in self._pending_commanded_switches.items():
                by_suffix.pop(suffix, None)
                by_suffix[suffix] = target
        out = {species for species in by_suffix.values() if species}
        if side == self.player_side:
            out.update(self._pending_switch_out_species)
        return out

    def _resolve_active_slot(self, target_id: str, is_opponent: bool) -> str | None:
        """Map a parsed species name to a currently-active slot on the right side."""
        side = self.opponent_side if is_opponent else self.player_side
        target_key = roster_species_key(target_id)
        if not target_key or len(target_key) < 3:
            return None
        candidates = self._active_slots_for_side(side)
        # 1. Exact roster-species match on active slots.
        for slot in candidates:
            if roster_species_key(self.state.mons[slot].species) == target_key:
                return slot
        # 2. Substring match (OCR truncation / form differences); both sides long.
        if len(target_key) >= 4:
            for slot in candidates:
                species = self.state.mons[slot].species
                if species and (species in target_id or target_id in species):
                    return slot
        # 3. Inactive mon on that side (log line arrived before sprite latch).
        for slot, mon in self.state.mons.items():
            if not slot.startswith(side) or not mon.species or mon.fainted:
                continue
            if roster_species_key(mon.species) == target_key:
                return slot
        # 4. Unambiguous fallback: a single active mon on that side.
        if len(candidates) == 1:
            return candidates[0]
        return None

    def _resolve_active_by_species(self, target_id: str) -> str | None:
        """Find a slot on either side whose species matches (no side hint).

        Used for the ability/item banner, which names the holder but not its side.
        Prefers active mons, then any known mon with that species (switch-in
        abilities often fire before the sprite latch marks the mon active).
        """
        target_key = roster_species_key(target_id)
        if not target_key or len(target_key) < 3:
            return None
        actives = [
            (slot, mon)
            for slot, mon in self.state.mons.items()
            if mon.active and not mon.fainted and mon.hp > 0 and mon.species
        ]
        for slot, mon in actives:
            if roster_species_key(mon.species) == target_key:
                return slot
        if len(target_key) >= 4:
            for slot, mon in actives:
                if mon.species in target_id or target_id in mon.species:
                    return slot
        for slot, mon in self.state.mons.items():
            if (
                mon.species
                and not mon.fainted
                and roster_species_key(mon.species) == target_key
            ):
                return slot
        return None

    def _resolve_unique_species_slot(self, target_id: str) -> str | None:
        """Resolve an exact species across both sides when the OCR omits side text.

        Champions sometimes prints ``Raichu fainted!`` instead of ``The opposing
        Raichu fainted!``.  Prefer a unique exact identity over the parser's side
        hint, but decline mirror matches so a same-species matchup remains safe.
        """
        target_key = roster_species_key(target_id)
        if not target_key or len(target_key) < 3:
            return None
        active = [
            slot
            for slot, mon in self.state.mons.items()
            if mon.active
            and not mon.fainted
            and mon.hp > 0
            and mon.species
            and roster_species_key(mon.species) == target_key
        ]
        if len(active) == 1:
            return active[0]
        if len(active) > 1:
            return None
        known = [
            slot
            for slot, mon in self.state.mons.items()
            if (
                mon.species
                and not mon.fainted
                and roster_species_key(mon.species) == target_key
            )
        ]
        return known[0] if len(known) == 1 else None

    def _accept_species_read(
        self,
        mon: MonPerspective,
        species: str,
        *,
        side: str,
        slot_data: dict[str, Any],
        hp: int,
        max_hp: int,
        from_sprite: bool = False,
        allow_faint_revival: bool = False,
    ) -> bool:
        """Whether a new sprite/name read may replace the slot's current species.

        Living actives are sticky: empty-field / wrong-icon frames must not flip
        Ceruledge→Incineroar or Absol→Garchomp. Switches are accepted when HP
        identity proves a different mon (ally max-HP profile) or the prior mon
        already fainted / left.
        """
        prev = mon.species
        authoritative = self._authoritative_active.get(mon.slot)
        if (
            authoritative
            and from_sprite
            and not allow_faint_revival
            and roster_species_key(authoritative) != roster_species_key(species)
            and side != self.player_side
        ):
            # A two-lead send-out can be OCR'd in the opposite left/right order.
            # Preserve that established identity correction when the observed
            # species is the partner slot's authoritative occupant; otherwise a
            # weak icon is not allowed to rename the physical slot.
            partner_match = any(
                other_slot != mon.slot
                and other_slot.startswith(side)
                and roster_species_key(self._authoritative_active.get(other_slot, ""))
                == roster_species_key(species)
                for other_slot in (f"{side}a", f"{side}b")
            )
            if not partner_match:
                return False
        # Faint is terminal for a battle-scoped identity.  Even a high-confidence
        # stale HUD read must not resurrect the same species; only a different
        # species arriving through an explicit send-out path may occupy the slot.
        if (
            mon.fainted
            and prev
            and roster_species_key(prev) == roster_species_key(species)
            and not allow_faint_revival
        ):
            return False
        if not allow_faint_revival:
            # A roster species that has already been explicitly fainted cannot
            # appear in a different physical slot merely because a stale sprite
            # was retained there (including an otherwise empty slot). Showdown's
            # Species Clause makes duplicate species an invalid explanation;
            # only a send-out or strong HUD may reopen the identity.
            species_key = roster_species_key(species)
            # The physical slot may already have been overwritten by the
            # replacement. Preserve the battle-scoped faint in per-species
            # memory so a stale HUD cannot resurrect the old occupant on the
            # next frame (the Jordan/Sneasler ghost regression).
            if any(
                memory_mon.fainted
                and memory_key.startswith(f"{side}:")
                and memory_mon.species
                and roster_species_key(memory_mon.species) == species_key
                for memory_key, memory_mon in self._mon_memory.items()
            ):
                return False
            if any(
                other_slot != mon.slot
                and other_slot.startswith(side)
                and other_mon.fainted
                and other_mon.species
                and roster_species_key(other_mon.species) == species_key
                for other_slot, other_mon in self.state.mons.items()
            ):
                return False
        if not prev or roster_species_key(prev) == roster_species_key(species):
            if mon.fainted and not allow_faint_revival:
                # A stale sprite/HP read must not resurrect a known faint.  The
                # explicit send-out path (or a caller-marked strong HUD read)
                # is the only safe way to reopen the slot.
                return False
            return True
        if mon.fainted and not allow_faint_revival:
            return False
        if mon.fainted or not mon.active or mon.hp <= 0:
            return True

        if side != self.player_side and from_sprite:
            if self._species_is_known(species, is_opponent=True):
                duplicate_on_partner = False
                for other_slot, other_mon in self.state.mons.items():
                    if (
                        other_slot != mon.slot
                        and other_slot.startswith(side)
                        and other_mon.active
                        and not other_mon.fainted
                        and other_mon.species
                        and roster_species_key(other_mon.species)
                        == roster_species_key(species)
                    ):
                        duplicate_on_partner = True
                        break
                if not duplicate_on_partner:
                    return True

        # Left/right correction: the new species is already on the partner slot,
        # and both bars look like full-HP leads (sent-out order was swapped).
        for other_slot, other_mon in self.state.mons.items():
            if (
                other_slot != mon.slot
                and other_slot.startswith(side)
                and other_mon.species
                and roster_species_key(other_mon.species) == roster_species_key(species)
            ):
                if mon.max_hp > 0 and other_mon.max_hp > 0:
                    pct_self = 100.0 * mon.hp / mon.max_hp
                    pct_other = 100.0 * other_mon.hp / other_mon.max_hp
                    if pct_self >= 95 and pct_other >= 95:
                        return True
                break

        if side == self.player_side:
            # Ally: a real switch changes the HP fraction identity (max HP).
            if max_hp <= 0:
                return False
            if mon.max_hp > 0 and max_hp == int(mon.max_hp):
                return False
            profile = self._known_team.get(roster_species_key(species)) or {}
            new_max = int(profile.get("max_hp") or 0)
            # If we know the incomer's max HP, OCR must match it.
            if new_max > 0 and max_hp != new_max:
                return False
            return True

        # Enemy: reject flips when the HP bar looks like the same mon (within 20%).
        new_pct = slot_data.get("hp_percent")
        if new_pct is None and max_hp > 0:
            new_pct = 100.0 * hp / max_hp
        old_pct = 100.0 * mon.hp / mon.max_hp if mon.max_hp > 0 else None
        if new_pct is not None and old_pct is not None:
            # Replacement: prior nearly dead, new bar healthy.
            if old_pct <= 5 and float(new_pct) >= 50:
                return True
            # Same bar, different icon — usually keep prior (Froslass↔Chandelure at
            # 44%). Exception: both bars healthy and the new species is not already
            # on-field (full-HP switch-in when we missed faint / sent-out).
            if abs(float(new_pct) - old_pct) <= 20:
                # Full-HP switch-in only (both bars essentially full). A 100→91
                # misread of Absol as Garchomp must not count.
                if (
                    float(new_pct) >= 95
                    and float(old_pct) >= 95
                    and abs(float(new_pct) - old_pct) <= 5
                ):
                    on_field = {
                        roster_species_key(m.species)
                        for m in self.state.mons.values()
                        if m.active and not m.fainted and m.species
                    }
                    on_field.discard(roster_species_key(prev))
                    if roster_species_key(species) not in on_field:
                        return True
                return False
        # Ambiguous enemy flip — keep prior until a faint / sent-out log resolves it.
        return False

    def _apply_hp_read(
        self,
        mon: MonPerspective,
        *,
        hp: int,
        max_hp: int,
        species: str | None,
        allow_faint_revival: bool = False,
    ) -> None:
        """Update HP without resurrecting a fainted mon from a junk 0% bar."""
        if max_hp <= 0:
            return
        if mon.fainted and hp <= 0:
            return
        if mon.fainted and hp > 0:
            # Positive bars alone are not enough: stale opponent HUD artwork has
            # previously revived a fainted identity and created ghost targets.
            if not allow_faint_revival:
                return
            mon.fainted = False
            mon.active = True
        if hp > 0:
            # A positive read confirms that the one-transition Focus Sash guard is
            # no longer needed; a later explicit zero may represent a real KO.
            mon.focus_sash_survived = False
        mon.max_hp = max_hp
        mon.hp = max(0, min(hp, max_hp))
        mon.fainted = mon.hp <= 0
        if mon.fainted:
            mon.active = False
            self.state.active.pop(mon.slot, None)
        elif mon.active and mon.species:
            self.state.active[mon.slot] = mon.species
        if mon.species:
            mon.seen = True

    def _species_is_known(self, species_id: str, *, is_opponent: bool | None = None) -> bool:
        """True when ``species_id`` appears on a known roster / preview list."""
        key = roster_species_key(species_id)
        if not key:
            return False
        pools: list[list[str] | set[str]] = []
        if is_opponent is not False:
            pools.append(self.enemy_species or [])
            pools.append(self.state.team_roster.get(self.opponent_side, []) or [])
        if is_opponent is not True:
            pools.append(self.known_team_species or [])
            pools.append(self.ally_species or [])
            pools.append(self.state.team_roster.get(self.player_side, []) or [])
        for pool in pools:
            for s in pool:
                if s and roster_species_key(s) == key:
                    return True
        return False

    def _ensure_species_slot(self, species_id: str, *, is_opponent: bool) -> str | None:
        """Return a slot for ``species_id``, creating/placing it on the side if needed.

        Passive log collection often sees ability/faint lines before field sprites
        latch; seeding the mon lets those events apply instead of being dropped.
        """
        species = to_id_str(species_id)
        if not species or species == "unknown":
            return None
        existing = self._resolve_active_slot(species, is_opponent)
        if existing:
            return existing
        existing = self._resolve_active_by_species(species)
        if existing:
            return existing

        side = self.opponent_side if is_opponent else self.player_side
        species_key = roster_species_key(species)
        if any(
            mon.species
            and mon.fainted
            and roster_species_key(mon.species) == species_key
            for slot, mon in self.state.mons.items()
            if slot.startswith(side)
        ):
            # A late/stale subtitle for a fainted species must not create a new
            # active slot. Only the explicit ``sent_out`` path (or a caller
            # supplied strong HUD observation) may reopen it.
            return None
        positions = ("a", "b") if self.battle_format == "doubles" else ("a",)
        # Prefer an empty / fainted / inactive slot.
        target: str | None = None
        for pos in positions:
            slot = f"{side}{pos}"
            mon = self.state.mons.get(slot)
            if mon is None or not mon.species or mon.fainted or not mon.active:
                target = slot
                break
        if target is None:
            target = f"{side}{positions[0]}"
        mon = self._ensure_mon(target)
        prev = mon.species
        if prev and roster_species_key(prev) != roster_species_key(species):
            self._reset_volatiles_on_switch_in(mon, target, side, species)
        mon.species = species
        mon.active = True
        mon.seen = True
        mon.fainted = False
        if mon.max_hp <= 0:
            mon.max_hp = 100
            mon.hp = 100
        self._assign_team_index(target, species)
        self.state.active[target] = species
        roster = self.state.team_roster.setdefault(side, [])
        if species not in roster:
            roster.append(species)
        brought = self.state.brought_species.setdefault(side, set())
        brought.add(roster_species_key(species))
        if side == self.player_side:
            self._apply_known_profile(mon)
        return target

    def _register_protect_success(self, slot: str, *, is_opponent: bool) -> None:
        """Bump a mon's consecutive-Protect counter on an *observed* success.

        Mirrors BC training (``log_tracker._end_of_turn``), which increments
        ``protect_counter`` only when a Protect actually activated, not when the
        move was merely selected. Driven by a "<mon> protected itself" log line.
        """
        mon = self.state.mons.get(slot)
        if mon is None:
            return
        if is_opponent:
            mon.protect_counter = min(int(getattr(mon, "protect_counter", 0)) + 1, 4095)
            return
        suffix = slot[len(self.player_side):]
        species = roster_species_key(mon.species) if mon.species else None
        streak_species, streak_n = self._protect_streak.get(suffix, (None, 0))
        streak_n = streak_n + 1 if streak_species == species else 1
        self._protect_streak[suffix] = (species, streak_n)
        mon.protect_counter = min(streak_n, 4095)

    def _clear_pending_protect(self, slot: str) -> None:
        self._pending_protect_slots = [s for s in self._pending_protect_slots if s != slot]

    def _register_protect_fail(self, slot: str | None, *, is_opponent: bool) -> bool:
        """Reset consecutive-Protect counter when a protect move fails to activate."""
        if slot is None:
            side = self.opponent_side if is_opponent else self.player_side
            pending = [s for s in self._pending_protect_slots if s.startswith(side)]
            slot = pending[-1] if pending else None
        if slot is None:
            return False
        self._clear_pending_protect(slot)
        mon = self.state.mons.get(slot)
        if mon is None:
            return False
        mon.protect_counter = 0
        if not is_opponent:
            sp = roster_species_key(mon.species) if mon.species else None
            self._protect_streak[slot[len(self.player_side):]] = (sp, 0)
        return True

    def _apply_sent_out(self, event: dict[str, Any]) -> bool:
        """Place species from a ``sent out`` / ``Go!`` log line into active slots.

        Doubles lead lines name both mons (``A and B``) and fill slots a then b in
        that order. Mid-battle single replacements fill the first empty / fainted /
        inactive slot. Sprite perception on the next turn-decision can still correct
        left/right if the log order disagrees with the HUD.
        """
        is_opponent = bool(event.get("is_opponent", False))
        side = self.opponent_side if is_opponent else self.player_side
        species_list = [
            to_id_str(s) for s in (event.get("species") or []) if s and to_id_str(s) != "unknown"
        ]
        if not species_list:
            return False

        # Prefer known roster / preview ids when OCR is close (Kommo-0, Raichul).
        known = {
            roster_species_key(s): to_id_str(s)
            for s in (self.state.team_roster.get(side, []) or [])
            if s
        }
        if is_opponent:
            for s in self.enemy_species:
                if s and s != "unknown":
                    known[roster_species_key(s)] = to_id_str(s)
        else:
            for s in self.known_team_species or self.ally_species:
                if s and s != "unknown":
                    known[roster_species_key(s)] = to_id_str(s)

        snapped: list[str] = []
        for sp in species_list:
            key = roster_species_key(sp)
            if key in known:
                snapped.append(known[key])
                continue
            # Fuzzy against known roster keys.
            match = None
            for k, vid in known.items():
                if k in key or key in k or (len(key) >= 4 and difflib.SequenceMatcher(None, key, k).ratio() >= 0.72):
                    match = vid
                    break
            snapped.append(match or sp)
        species_list = snapped

        positions = ("a", "b") if self.battle_format == "doubles" else ("a",)
        slots = [f"{side}{p}" for p in positions]

        assignments: list[tuple[str, str]] = []
        if len(species_list) >= 2 and len(slots) >= 2:
            assignments = list(zip(slots, species_list[:2]))
        elif len(species_list) == 1:
            species = species_list[0]
            target: str | None = None
            # A commanded switch is latched before its subtitle appears. Prefer
            # that exact destination even while the outgoing sprite still occupies
            # the slot; otherwise two apparently-live slots make a valid "Go!"
            # announcement look unresolved.
            if not is_opponent:
                for suffix, pending_species in self._pending_commanded_switches.items():
                    if roster_species_key(pending_species) == roster_species_key(species):
                        target = f"{side}{suffix}"
                        break
            for slot in slots:
                if target is not None:
                    break
                mon = self.state.mons.get(slot)
                if mon is None or not mon.species or mon.fainted or not mon.active:
                    target = slot
                    break
            if target is None and len(slots) == 1:
                target = slots[0]
            if target is None:
                # A board read may have latched the incomer before the subtitle.
                # Treat the matching active announcement as an idempotent success.
                if any(
                    mon is not None
                    and mon.active
                    and not mon.fainted
                    and roster_species_key(mon.species) == roster_species_key(species)
                    for mon in (self.state.mons.get(slot) for slot in slots)
                ):
                    return True
                # Both slots occupied by living actives — still record roster reveal.
                roster = self.state.team_roster.setdefault(side, [])
                brought = self.state.brought_species.setdefault(side, set())
                changed = False
                if species not in roster:
                    roster.append(species)
                    changed = True
                species_key = roster_species_key(species)
                if species_key not in brought:
                    brought.add(species_key)
                    changed = True
                return changed
            assignments = [(target, species)]
        else:
            return False

        changed = False
        handled = False
        for slot, species in assignments:
            # An explicit send-out is stronger than HUD corroboration and
            # resolves a pending withdrawal immediately.
            self._pending_replacement_slots.pop(slot, None)
            self._pending_replacement_candidates.pop(slot, None)
            mon = self._ensure_mon(slot)
            prev = mon.species
            if prev and roster_species_key(prev) == roster_species_key(species):
                self._authoritative_active[slot] = species
                handled = True
                if mon.fainted:
                    # An explicit send-out is authoritative.  OCR may repeat a
                    # stale line, but a real replacement is the one safe event
                    # that can reopen a battle-scoped identity after a faint.
                    mon.fainted = False
                    mon.active = True
                    mon.transformed_species = ""
                    mon.focus_sash_survived = False
                    self.state.active[slot] = mon.species
                    if mon.hp <= 0 and mon.max_hp > 0:
                        mon.hp = mon.max_hp
                    changed = True
                    continue
                if not mon.active:
                    mon.active = True
                    mon.fainted = False
                    mon.transformed_species = ""
                    mon.focus_sash_survived = False
                    self.state.active[slot] = mon.species
                    if mon.hp <= 0 and mon.max_hp > 0:
                        mon.hp = mon.max_hp
                    changed = True
                continue
            if prev and roster_species_key(prev) != roster_species_key(species):
                self._reset_volatiles_on_switch_in(mon, slot, side, species)
            mon.species = species
            self._authoritative_active[slot] = species
            mon.active = True
            mon.seen = True
            mon.fainted = False
            mon.focus_sash_survived = False
            if mon.max_hp <= 0:
                mon.max_hp = 100
                mon.hp = 100
            elif mon.hp <= 0:
                mon.hp = mon.max_hp
            self._assign_team_index(slot, species)
            self.state.active[slot] = species
            roster = self.state.team_roster.setdefault(side, [])
            if species not in roster:
                roster.append(species)
            brought = self.state.brought_species.setdefault(side, set())
            brought.add(roster_species_key(species))
            if side == self.player_side:
                self._apply_known_profile(mon)
            changed = True
            handled = True
        return changed or handled

    def _apply_switch_out(self, event: dict[str, Any]) -> bool:
        """Persist and vacate a named active before its replacement arrives."""
        target = str(event.get("target") or "")
        if not target:
            return False
        is_opponent = bool(event.get("is_opponent", False))
        slot = self._resolve_unique_species_slot(target)
        if slot is None:
            slot = self._resolve_active_slot(target, is_opponent)
        if slot is None:
            return False
        mon = self.state.mons.get(slot)
        if mon is None or not mon.species:
            return False
        if mon.species:
            self._mon_memory[self._mem_key(slot[:2], mon.species)] = copy.deepcopy(mon)
            self._pending_replacement_slots[slot] = roster_species_key(mon.species)
            self._pending_replacement_candidates.pop(slot, None)
            if slot.startswith(self.player_side):
                suffix = slot[len(self.player_side):]
                # A normal commanded switch makes its outgoing mon legal bench
                # immediately. Only an uncommanded pivot must be barred from
                # selecting itself in the replacement prompt it just created.
                if suffix not in self._pending_commanded_switches:
                    self._pending_switch_out_species.add(roster_species_key(mon.species))
        mon.active = False
        self.state.active.pop(slot, None)
        # The old authoritative identity is no longer valid for this physical
        # slot; a replacement may be established by a later send-out or two
        # compatible HUD observations.
        self._authoritative_active.pop(slot, None)
        self._clear_pending_protect(slot)
        return True

    def _apply_log_event(self, event: dict[str, Any] | None) -> bool:
        """Mutate internal state from a battle_log_parser event dict.

        Returns ``True`` when the event changed state. Field-wide events (weather,
        terrain) always apply; subject events require resolving an active slot.
        """
        if not isinstance(event, dict):
            return False
        kind = event.get("type")

        if kind == "flavor":
            # Effectiveness / recoil / crit / multi-hit — acknowledged, no state.
            return True
        if kind == "weather":
            self.state.field.weather = str(event.get("weather", ""))
            return True
        if kind == "terrain":
            self.state.field.terrain = str(event.get("terrain", ""))
            return True
        if kind == "side_condition":
            return self._apply_side_condition(event)
        if kind == "field_effect":
            effect = to_id_str(str(event.get("effect", "")))
            if effect == "trickroom" or effect == "trick_room":
                self.state.field.trick_room = bool(event.get("active", True))
                return True
            return False

        # A single doubles subtitle can report both simultaneous faints. Apply
        # each named target independently so replacement slots are both released
        # before the subsequent send-out event.
        if kind == "faint" and isinstance(event.get("targets"), list):
            changed = False
            for target_info in event["targets"]:
                if not isinstance(target_info, dict) or not target_info.get("target"):
                    continue
                single = dict(event)
                single.pop("targets", None)
                single.update(target_info)
                changed = self.apply_log_event(single) or changed
            return changed

        # ``move_failure`` is an explicit no-op for state mutation.  In
        # particular, it must not reveal the blocked move, advance choice locks,
        # or count as a successful Protect/attack.
        if kind == "move_failure":
            return True

        if kind == "ability_item":
            holder = str(event.get("holder") or "")
            name_id = str(event.get("name_id") or "")
            if not holder or not name_id:
                return False
            # Popup OCR can append a digit to a held-item name (for example
            # ``focussash3``).  Fail closed before touching the mon; accepting it
            # would poison item visibility and Choice/Focus-Sash behavior.
            if event.get("subtype") == "item" and any(ch.isdigit() for ch in name_id):
                return False
            slot = self._resolve_active_by_species(holder)
            if slot is None:
                # Switch-in banners often fire before the sprite latch; seed the mon
                # only when it belongs to a known roster (never invent random species).
                is_opp = bool(event.get("is_opponent", False))
                if self._species_is_known(holder, is_opponent=False):
                    is_opp = False
                elif self._species_is_known(holder, is_opponent=True):
                    is_opp = True
                elif not self._species_is_known(holder):
                    return False
                slot = self._ensure_species_slot(holder, is_opponent=is_opp)
            if slot is None:
                return False
            mon = self.state.mons[slot]
            changed = False
            if event.get("subtype") == "ability":
                if mon.ability != name_id or not mon.ability_revealed:
                    mon.ability = name_id
                    mon.ability_revealed = True
                    changed = True
            else:
                if mon.item != name_id or not mon.item_revealed:
                    mon.item = name_id
                    mon.item_revealed = True
                    changed = True
            # Persist into per-species memory so a later switch-out keeps the reveal.
            if mon.species:
                self._mon_memory[self._mem_key(slot[:2], mon.species)] = copy.deepcopy(mon)
            # Idempotent success: already-known reveals still count as applied.
            return True if (changed or mon.ability_revealed or mon.item_revealed) else False

        if kind == "transform":
            user = str(event.get("user") or "")
            transformed = roster_species_key(str(event.get("transformed_species") or ""))
            if not user or not transformed:
                return False
            is_opp = bool(event.get("is_opponent", False))
            slot = self._resolve_unique_species_slot(user)
            if slot is None:
                slot = self._resolve_active_slot(user, is_opp)
            if slot is None and self._species_is_known(user, is_opponent=is_opp):
                slot = self._ensure_species_slot(user, is_opponent=is_opp)
            if slot is None:
                return False
            mon = self.state.mons[slot]
            changed = mon.transformed_species != transformed
            mon.transformed_species = transformed
            # When the copied form is already visible on our board, its revealed
            # move set is valid information for a transformed Ditto.  Preserve
            # Ditto's roster species while copying only the temporary move view.
            target_slot = self._resolve_unique_species_slot(transformed)
            if target_slot is not None:
                target_mon = self.state.mons.get(target_slot)
                if target_mon is not None and target_mon.moves and mon.moves != target_mon.moves:
                    mon.moves = list(target_mon.moves)
                    self._refresh_move_disabled(mon)
                    changed = True
            return changed or bool(mon.transformed_species)

        if kind == "sent_out":
            return self._apply_sent_out(event)
        if kind == "switch_out":
            return self._apply_switch_out(event)

        if kind == "protect_fail":
            target = str(event.get("target") or "")
            is_opp = bool(event.get("is_opponent", False))
            if target:
                fail_slot = self._resolve_active_by_species(target)
                if fail_slot is None:
                    fail_slot = self._ensure_species_slot(target, is_opponent=is_opp)
                return self._register_protect_fail(fail_slot, is_opponent=is_opp)
            pending = self._pending_protect_slots[-1] if self._pending_protect_slots else None
            if pending:
                is_opp = pending.startswith(self.opponent_side)
                return self._register_protect_fail(pending, is_opponent=is_opp)
            # A bare "But it failed!" follows many moves, not only Protect.
            # With no pending Protect it is still a recognized no-state-change
            # message, so do not surface it as an unresolved live-state error.
            return True

        # Spread stat changes are displayed as one subtitle (for example,
        # "Garchomp and Scovillain's accuracy fell"). Apply the canonical change
        # to every named active instead of silently keeping only one target.
        if kind == "stat_boost" and isinstance(event.get("targets"), list):
            changed = False
            for target_info in event["targets"]:
                if not isinstance(target_info, dict) or not target_info.get("target"):
                    continue
                single = dict(event)
                single.pop("targets", None)
                single.update(target_info)
                changed = self.apply_log_event(single) or changed
            return changed

        is_opponent = bool(event.get("is_opponent", False))
        # Opponent Taunt names no target on the move line. Arm a wait even when the
        # user species isn't on our board yet so the next decision doesn't fire
        # status moves before "fell for the taunt" arrives.
        if (
            kind == "move"
            and to_id_str(str(event.get("move", ""))) == "taunt"
            and is_opponent
        ):
            self.taunt_resolution_pending = True
        subject = str(event.get("target") or event.get("user") or "")
        if not subject:
            return False
        if kind == "faint":
            # Board perception can observe an empty HP panel before the faint
            # subtitle reaches OCR.  In that ordering the species is already a
            # monotonic inactive faint and active-slot resolution intentionally
            # refuses to reopen it.  Treat the later matching subtitle as an
            # idempotent confirmation instead of reporting an unresolved event.
            side = self.opponent_side if is_opponent else self.player_side
            species_key = roster_species_key(subject)
            already_fainted = any(
                slot.startswith(side)
                and mon.species
                and roster_species_key(mon.species) == species_key
                and mon.fainted
                and not mon.active
                for slot, mon in self.state.mons.items()
            )
            if not already_fainted:
                remembered = self._mon_memory.get(self._mem_key(side, subject))
                already_fainted = bool(
                    remembered is not None
                    and remembered.fainted
                    and not remembered.active
                )
            if already_fainted:
                return True
        slot = self._resolve_unique_species_slot(subject)
        if slot is None:
            slot = self._resolve_active_slot(subject, is_opponent)
        if slot is None and self._species_is_known(subject, is_opponent=is_opponent):
            # Faint / move / status for a known mon we have not sprite-latched yet.
            slot = self._ensure_species_slot(subject, is_opponent=is_opponent)
        if slot is None:
            # Pending Taunt still counts as handled for the wait latch.
            return kind == "move" and to_id_str(str(event.get("move", ""))) == "taunt" and is_opponent
        mon = self.state.mons[slot]
        # A unique exact species match is stronger than a missing/garbled
        # ``The opposing`` prefix.  Downstream Protect/Taunt bookkeeping should
        # follow the resolved slot's actual side.
        is_opponent = slot.startswith(self.opponent_side)

        if kind == "stat_copy":
            source = str(event.get("source") or "")
            if not source:
                return False
            source_slot = self._resolve_unique_species_slot(source)
            if source_slot is None:
                source_slot = self._resolve_active_slot(
                    source, bool(event.get("source_is_opponent", False))
                )
            source_mon = self.state.mons.get(source_slot) if source_slot else None
            if source_mon is None:
                return False
            mon.boosts = dict(source_mon.boosts)
            return True
        if kind == "stat_boost":
            amount = int(event.get("amount", 0))
            set_to = event.get("set_to")
            changed = False
            for stat in event.get("stats", []):
                new_val = (
                    max(-6, min(6, int(set_to)))
                    if set_to is not None
                    else max(-6, min(6, mon.boosts.get(stat, 0) + amount))
                )
                if new_val != mon.boosts.get(stat, 0):
                    changed = True
                mon.boosts[stat] = new_val
            return changed
        if kind == "stat_restore":
            # White Herb restores only lowered stages; positive boosts remain.
            for stat, amount in list(mon.boosts.items()):
                if amount < 0:
                    mon.boosts[stat] = 0
            if to_id_str(str(event.get("item") or "")) == "whiteherb":
                mon.item = ""
                mon.item_revealed = True
            return True
        if kind == "faint":
            mon.hp = 0
            mon.fainted = True
            mon.active = False
            mon.transformed_species = ""
            mon.focus_sash_survived = False
            # Persist the faint into per-species memory *now*: the mon may be
            # replaced before the next perception read, after which it only exists
            # as a bench token reconstructed from memory. Without this it reverts to
            # its last-alive snapshot and the switch mask offers a dead mon.
            if mon.species:
                self._mon_memory[self._mem_key(slot[:2], mon.species)] = copy.deepcopy(mon)
            return True
        if kind == "status":
            mon.status = str(event.get("status", ""))
            return True
        if kind == "item_lost":
            if to_id_str(str(event.get("item") or "")) == "focussash":
                # Focus Sash's "hung on" subtitle is explicit evidence that the
                # hit did not KO the mon.  Preserve a positive HP floor until the
                # next positive HUD or an explicit faint/send-out event.
                mon.focus_sash_survived = True
                if mon.hp <= 0:
                    mon.hp = 1
                mon.fainted = False
                mon.active = True
            mon.item = ""
            mon.item_revealed = True
            if mon.species:
                self._mon_memory[self._mem_key(slot[:2], mon.species)] = copy.deepcopy(mon)
            return True
        if kind == "volatile":
            vol = to_id_str(str(event.get("volatile", "")))
            if not vol:
                return False
            active = bool(event.get("active", True))
            if vol == "disable":
                # Only one move can be disabled at a time. Preserve a delimiter
                # internally (to_id_str would erase it) so the exact move can be
                # reconstructed when building move_disabled.
                mon.volatiles = {
                    item for item in mon.volatiles if not item.startswith("disable:")
                }
                if active:
                    move = to_id_str(str(event.get("move", "")))
                    if not move:
                        return False
                    mon.volatiles.add(f"disable:{move}")
            elif active:
                mon.volatiles.add(vol)
            else:
                mon.volatiles.discard(vol)
            self._refresh_move_disabled(mon)
            # Victim named — no longer waiting on the Taunt resolution line.
            if vol == "taunt":
                self.taunt_resolution_pending = False
            return True
        if kind == "protect":
            self._clear_pending_protect(slot)
            self._register_protect_success(slot, is_opponent=is_opponent)
            return True
        if kind == "mega_evolve":
            mon.mega = True
            mon.can_mega = False
            side = slot[:2]
            self.state.team_mega_used[side] = True
            # A Champions team may carry more than one Mega Stone, but only one
            # member may Mega Evolve per battle.  Clear the alternative now and
            # keep it cleared when it later switches in via _apply_known_profile.
            for other_slot, other in self.state.mons.items():
                if other_slot.startswith(side) and other is not mon:
                    other.can_mega = False
            return True
        if kind == "move":
            move_id = str(event.get("move", ""))
            if not move_id:
                return False
            # Do not let OCR invent an action vocabulary entry (for example the
            # recurring ``jetlaqua`` read).  Unknown moves must remain visible in
            # the audit as unresolved, but cannot mutate move reveals, choice
            # locks, or last-move features.
            try:
                from src.cv_bridge.battle_log_parser import _load_move_vocab

                move_vocab = _load_move_vocab()
            except Exception:
                move_vocab = frozenset()
            # A missing vocabulary is also fail-closed: accepting arbitrary OCR
            # here would let a parser/dependency failure invent a move identity.
            if not move_vocab or to_id_str(move_id) not in move_vocab:
                return False
            apply_reveal_move(mon, move_id)
            mon._turn_move_id = move_vocab_id(move_id)
            mon.last_move_id = mon._turn_move_id
            self._refresh_move_disabled(mon)
            # Mirror training's ``_record_move``: a non-Protect move breaks the
            # streak. (Protect success is counted separately on its own log line.)
            # This is the reset path for the *opponent*, whose moves we only see
            # via the log; our own reset also runs in ``record_committed_move``.
            if move_id in _PROTECT_MOVES:
                self._pending_protect_slots.append(slot)
                if len(self._pending_protect_slots) > 8:
                    self._pending_protect_slots = self._pending_protect_slots[-8:]
            else:
                mon.protect_counter = 0
                self._clear_pending_protect(slot)
                if not is_opponent:
                    sp = roster_species_key(mon.species) if mon.species else None
                    self._protect_streak[slot[len(self.player_side):]] = (sp, 0)
            # Manual/no-tap captures still produce an authoritative ``used``
            # line.  Feed our own observed action through the same Choice-item
            # lock path as a committed command so the next packet cannot suggest
            # an illegal move after Brave Bird/other Choice-locked actions.
            if not is_opponent and slot.startswith(self.player_side):
                self.record_committed_move(slot[len(self.player_side):], move_id)
            return True
        return False

    def _canonicalize_event_side(self, event: dict[str, Any]) -> dict[str, Any]:
        """Correct OCR side flags from the closed rosters when unambiguous."""
        return canonicalize_event_side(
            event,
            ally_species=(self.known_team_species + self.ally_species
                          + list(self.state.team_roster.get(self.player_side, []))),
            opponent_species=(self.enemy_species
                              + list(self.state.team_roster.get(self.opponent_side, []))),
        )

    def apply_log_event(self, event: dict[str, Any] | None) -> bool:
        """Apply an event, then reconcile both sides as one board.

        Keeping the reconciliation outside individual event handlers is
        important: a simultaneous faint, a side-less subtitle, and a replacement
        can each arrive in separate OCR frames, but the model must only see the
        resulting coherent board.
        """
        if isinstance(event, dict):
            event = self._canonicalize_event_side(event)
        applied = self._apply_log_event(event)
        self._reconcile_active_identities()
        return applied

    def _apply_side_condition(self, event: dict[str, Any]) -> bool:
        """Apply a side-wide condition (Safeguard, etc.) from log text."""
        cond = to_id_str(str(event.get("condition", "")))
        if not cond:
            return False
        is_opponent = bool(event.get("is_opponent", False))
        active = bool(event.get("active", True))
        side_key = self.opponent_side if is_opponent else self.player_side
        suffix = side_key
        turn_conditions = {
            "tailwind": (f"tailwind_{suffix}", 4),
            "reflect": (f"reflect_{suffix}", 5),
            "lightscreen": (f"light_screen_{suffix}", 5),
            "auroraveil": (f"aurora_veil_{suffix}", 5),
        }
        if cond in turn_conditions:
            attr, turns = turn_conditions[cond]
            setattr(self.state.field, attr, turns if active else 0)
            if cond == "auroraveil":
                screen_turns = turns if active else 0
                setattr(self.state.field, f"reflect_{suffix}", screen_turns)
                setattr(self.state.field, f"light_screen_{suffix}", screen_turns)
            return True
        if cond == "safeguard":
            turns = 5 if active else 0
            if side_key == "p1":
                self.state.field.safeguard_p1 = turns
            else:
                self.state.field.safeguard_p2 = turns
            return True
        if cond == "toxicspikes":
            attr = "toxic_spikes_p1" if side_key == "p1" else "toxic_spikes_p2"
            current = int(getattr(self.state.field, attr, 0) or 0)
            if active:
                setattr(self.state.field, attr, min(2, current + 1))
            else:
                setattr(self.state.field, attr, 0)
            return True
        return False

    def ally_slot_suffix_for_species(self, species_id: str) -> str | None:
        """Active ally slot suffix ('a'/'b') for a species id, if on field."""
        from src.core.data.roster_profile import roster_species_key

        key = roster_species_key(species_id)
        for suffix in ("a", "b"):
            mon = self.state.mons.get(f"{self.player_side}{suffix}")
            if mon is None or not mon.active or mon.fainted or not mon.species:
                continue
            if roster_species_key(mon.species) == key:
                return suffix
        return None

    def apply_opponent_move_targets(
        self, move_event: dict[str, Any], target_slots: list[str]
    ) -> bool:
        """Attach HUD-detected ally slot target(s) to a recent opponent move."""
        slots = [s for s in target_slots if s in ("a", "b")]
        if not slots:
            return False
        species: list[str] = []
        for suffix in slots:
            mon = self.state.mons.get(f"{self.player_side}{suffix}")
            if mon is None or not mon.species:
                continue
            species.append(mon.species)
        move_event["move_targets"] = slots
        move_event["move_target_species"] = species
        return bool(species)

    @staticmethod
    def _refresh_move_disabled(mon: MonPerspective) -> None:
        """Recompute ``move_disabled`` from known moves + volatiles (e.g. Taunt)."""
        from src.core.data.move_utils import canonical_move_list, is_status_move

        moves = canonical_move_list(list(mon.moves or []))
        if not moves:
            mon.move_disabled = []
            return
        taunted = "taunt" in mon.volatiles
        disabled_moves = {
            item.split(":", 1)[1]
            for item in mon.volatiles
            if item.startswith("disable:") and ":" in item
        }
        mon.move_disabled = [
            bool((taunted and is_status_move(mv)) or to_id_str(mv) in disabled_moves)
            for mv in moves[:4]
        ]

    def to_battle_log_state(self) -> BattleLogState:
        return self.state.clone()

    def update_turn(self, battle_data: dict[str, Any], *, ui_state: str = "TURN_DECISION") -> BattleLogState:
        """Merge a turn-decision OCR payload (from extract_battle_data) into state."""
        return self.update_from_perception({"state": ui_state, "ocr": battle_data})

    def _bench_candidates(self, side: str) -> list[str]:
        """Species for a side's bench, in preference order (no duplicates/actives).

        Our side draws on the known Bring-3 (so unseen mons are still switch-legal);
        the opponent's bench is only the mons we've actually seen (first-person).
        """
        ordered: list[str] = []
        seen_keys: set[str] = set()
        if side == self.player_side:
            # Our brought lineup is authoritative once preview is known; before that,
            # fall back to the full known team so switches aren't spuriously illegal.
            # (Per-mon HP/state is still pulled from memory in ``_add_bench_mons``.)
            sources = list(self.brought_ally) or list(self.known_team_species)
        else:
            # The opponent bench is only what we've actually seen (first-person).
            sources = []
            prefix = f"{side}:"
            for key, mon in self._mon_memory.items():
                if key.startswith(prefix) and mon.species:
                    sources.append(mon.species)
        for species in sources:
            key = roster_species_key(species)
            if key and key not in seen_keys:
                seen_keys.add(key)
                ordered.append(species)
        return ordered

    def _add_bench_mons(self, state: BattleLogState, side: str, species_list: list[str]) -> None:
        # Don't re-add a species that already occupies a slot on this side -- whether
        # it's active OR a fainted active that hasn't been replaced yet. Otherwise a
        # just-fainted mon appears twice (dead in its slot + alive on the bench).
        existing_keys = {
            roster_species_key(mon.species)
            for slot, mon in state.mons.items()
            if slot.startswith(side) and mon.species
        }
        used_slots = {slot for slot in state.mons if slot.startswith(side)}
        bench_slots = [f"{side}{c}" for c in "bcdef"]
        placed = set(existing_keys)
        next_idx = 0
        for species in species_list:
            key = roster_species_key(species)
            if not key or key in placed:
                continue
            while next_idx < len(bench_slots) and bench_slots[next_idx] in used_slots:
                next_idx += 1
            if next_idx >= len(bench_slots):
                break
            slot = bench_slots[next_idx]
            next_idx += 1
            used_slots.add(slot)
            placed.add(key)
            mem = self._mon_memory.get(self._mem_key(side, species))
            mon = copy.deepcopy(mem) if mem is not None else MonPerspective(species=species)
            mon.slot = slot
            mon.active = False
            if not mon.species:
                mon.species = species
            if mon.max_hp <= 0 and not mon.fainted:
                mon.max_hp = 100
                mon.hp = 100
            state.mons[slot] = mon

    def _state_with_bench(self) -> BattleLogState:
        """Clone of the live state augmented with bench mons for encode + masking.

        Bench reconstruction lives here (not in ``self.state``) so slot-resolution
        of log events keeps operating on the real, observed actives only.
        """
        self._remember_actives()
        clone = self.state.clone()
        self._add_bench_mons(clone, self.player_side, self._bench_candidates(self.player_side))
        self._add_bench_mons(clone, self.opponent_side, self._bench_candidates(self.opponent_side))
        return clone

    def encode_snapshot(self, *, force_switch: bool = False) -> np.ndarray:
        """Single-turn (13, N_FIELDS) tensor from the current state (BC encoder).

        Encodes the bench-augmented view so bench tokens match the replay/eval
        encoder, and sets the same ``force_switch`` decision flag on token 0.
        """
        from src.core.data.state_tokenizer import encode_log_state

        return encode_log_state(
            self._state_with_bench(),
            self.player_side,
            format=self.battle_format,
            force_switch=force_switch,
        )

    def get_model_inputs(
        self, *, advance: bool = True
    ) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
        """Return (stacked_observation, per_slot_masks) for model inference.

        The observation is the rolling ``(TRAJECTORY_DEPTH * 13, N_FIELDS)`` tensor
        produced by the same ``encode_log_state`` / ``push_trajectory`` path used by
        BC training. Training appends exactly one frame to history per game turn, so
        ``advance`` must be ``True`` only once per turn. When re-deciding the *same*
        turn (e.g. a dropped action triggered recovery), pass ``advance=False`` to
        re-stack against the existing history without pushing a duplicate frame --
        otherwise the same turn would occupy two trajectory slots and diverge from
        the training stack.

        Trajectory parity: like training, the frame stored in history is the
        force-switch-free turn-start snapshot, while the stacked t0 frame carries
        the live ``force_switch`` flag. The legal-action mask is rebuilt from the
        same bench-augmented view so masked argmax matches offline eval / live.
        """
        from src.core.data.state_tokenizer import (
            TRAJECTORY_DEPTH,
            encode_log_state,
            push_trajectory,
            stack_trajectory,
        )

        # Derive from battle state, not the party-screen UI label: voluntary Pokemon
        # menu and forced replacement share the same red-pill party layout.
        force_switch = self.needs_force_switch()
        view = self._state_with_bench()
        snapshot = encode_log_state(
            view, self.player_side, format=self.battle_format, force_switch=force_switch
        )
        history_snapshot = (
            encode_log_state(view, self.player_side, format=self.battle_format, force_switch=False)
            if force_switch
            else snapshot
        )
        if not advance:
            # Re-decision of the same turn. The first (advance=True) call this turn
            # already appended this turn's frame to history, so stack against history
            # WITHOUT that trailing frame to reproduce the original observation
            # (rather than showing the same turn in two trajectory slots).
            prior = self._history[:-1] if self._history else []
            masks = self._legal_action_masks(state=view, force_switch=force_switch)
            return stack_trajectory(prior, snapshot, depth=TRAJECTORY_DEPTH), masks
        obs = push_trajectory(
            self._history,
            snapshot,
            depth=TRAJECTORY_DEPTH,
            maxlen=TRAJECTORY_DEPTH,
            history_snapshot=history_snapshot,
        )
        masks = self._legal_action_masks(state=view, force_switch=force_switch)
        return obs, masks

    def perception_belief_summary(self) -> dict[str, Any]:
        """Return visual uncertainty aligned to the current living actives."""

        active_slots = {
            slot
            for slot, mon in self.state.mons.items()
            if mon.active and not mon.fainted and mon.hp > 0
        }
        return self.perception_belief.summary(active_slots=active_slots)

    def record_committed_move(self, suffix: str, move_name: str | None) -> None:
        """Latch what *we* just told an active to do, so the next decision's input
        and masks reflect it. Keyed on our own choice (100% reliable) rather than
        flaky battle-log OCR.

        Updates three things on the active mon:
          * ``last_move_id`` -- the encoder feeds this to the model.
          * ``protect_counter`` -- consecutive *successful* Protect-family uses.
            BC training (``log_tracker``) only bumps this when a Protect actually
            activates (the ``-singleturn ...Protect`` hook), so we do NOT increment
            on commit here; the bump happens when a "<mon> protected itself" log
            line is observed (see ``_register_protect_success``). Committing a
            non-Protect move *resets* the streak, mirroring training's ``_record_move``.
          * Choice lock (item-gated) -- restricts the legal-move mask to this move.

        All reset implicitly when the slot's species changes (a switch).
        """
        if not move_name:
            return
        mon = self.state.mons.get(f"{self.player_side}{suffix}")
        if mon is None or not mon.active or mon.fainted:
            return
        mid = to_id_str(move_name)
        species = roster_species_key(mon.species)

        mon.last_move_id = move_vocab_id(mid)

        if mid not in _PROTECT_MOVES:
            self._protect_streak[suffix] = (species, 0)
            mon.protect_counter = 0

        if to_id_str(mon.item or "") in _CHOICE_ITEMS:
            self._choice_lock_species[suffix] = species
            self._choice_lock_move[suffix] = mid

    def record_committed_switch(self, suffix: str, target_species: str | None) -> None:
        """Latch an intended incomer until the next command HUD confirms the board."""
        target = roster_species_key(target_species or "")
        if suffix in {"a", "b"} and target:
            self._pending_commanded_switches[suffix] = target

    def choice_locked_move(self, suffix: str) -> str | None:
        """The move id this slot's Choice-item active is locked into, or None.

        Self-clears the lock when the slot is empty or its species changed (the
        mon switched out, so a Choice item no longer constrains it).
        """
        mon = self.state.mons.get(f"{self.player_side}{suffix}")
        if mon is None or not mon.active:
            self._choice_lock_move.pop(suffix, None)
            self._choice_lock_species.pop(suffix, None)
            return None
        locked = self._choice_lock_move.get(suffix)
        if not locked or mon.fainted:
            return None
        if to_id_str(mon.item or "") not in _CHOICE_ITEMS:
            return None
        if self._choice_lock_species.get(suffix) != roster_species_key(mon.species):
            self._choice_lock_move.pop(suffix, None)
            self._choice_lock_species.pop(suffix, None)
            return None
        return locked

    def active_party_rows(self) -> set[int]:
        """1-based party-screen rows occupied by our on-field (active) mons.

        The in-battle party / force-switch screen lists our brought team in
        preview-selection order, so a mon's row == its index in that order.
        Identifying actives by *species* (sprite-tracked, closed-set reconciled)
        is reliable even when the party-screen HP OCR disagrees with stale tracker
        HP -- which is what made the old HP-matching exclusion pick the still-active
        partner on a force switch.
        """
        brought = list(self.brought_ally) or list(
            self.state.team_roster.get(self.player_side, [])
        )
        if not brought:
            return set()
        brought_keys = [roster_species_key(s) for s in brought]
        rows: set[int] = set()
        for slot, mon in self.state.mons.items():
            if not slot.startswith(self.player_side):
                continue
            if not mon.active or mon.fainted or not mon.species:
                continue
            key = roster_species_key(mon.species)
            if key in brought_keys:
                rows.add(brought_keys.index(key) + 1)
        return rows

    def _apply_choice_lock(
        self, view: BattleLogState, masks: dict[str, np.ndarray]
    ) -> None:
        """Zero out non-locked move actions for Choice-locked actives.

        Switches (1-6) stay legal -- Choice only constrains moves. Pass (0) is
        reserved for an empty/fainted partner slot. Move *slot* numbering uses
        the full move list so it still lines up with the executor's button mapping.
        """
        from src.doubles.battle.move_order import (
            canonical_move_list,
            decode_move_action_index,
        )
        from src.doubles.data.log_action_mask import _legal_move_indices_for_mon

        for suffix, key in (("a", "slot_a"), ("b", "slot_b")):
            locked = self.choice_locked_move(suffix)
            if not locked:
                continue
            mon = view.mons.get(f"{self.player_side}{suffix}")
            if mon is None or not mon.moves:
                continue
            canon = [to_id_str(m) for m in canonical_move_list(list(mon.moves))]
            if locked not in canon:
                continue
            locked_slot = canon.index(locked) + 1
            mask = masks.get(key)
            if mask is None:
                continue
            for idx in range(7, len(mask)):
                if not mask[idx]:
                    continue
                move_slot, _toff, _mega, _tera = decode_move_action_index(idx)
                if move_slot != locked_slot:
                    mask[idx] = False
            if mask[7:].any():
                continue

            if mask[1:7].any():
                # Pass is an internal placeholder, not a command accepted for a
                # healthy live active. A Choice-locked mon whose move is disabled
                # must switch when a bench option exists.
                mask[0] = False
                continue

            # With no switch available, Champions accepts the locked unavailable
            # move and automatically substitutes Struggle. Restore only that
            # move's target variants so the executor triggers the game fallback
            # instead of waiting for the server timer.
            for idx in _legal_move_indices_for_mon(mon, ignore_disabled=True):
                move_slot, _toff, _mega, _tera = decode_move_action_index(idx)
                if move_slot == locked_slot:
                    mask[idx] = True
            if mask[7:].any():
                mask[0] = False
            elif not mask.any():
                mask[0] = True

    def _legal_action_masks(
        self,
        *,
        state: BattleLogState | None = None,
        force_switch: bool = False,
    ) -> dict[str, np.ndarray] | None:
        """Best-effort legality masks from the (bench-augmented) log view.

        Singles and doubles both reconstruct the same masks the BC eval path uses,
        so the CV decoder applies the identical legal-action filter before argmax.
        """
        self.last_mask_fault = None
        view = state if state is not None else self._state_with_bench()
        if self.battle_format == "singles":
            try:
                from src.singles.log_action_mask import singles_mask_for_eval

                sample_kind = "force_switch" if force_switch else "turn"
                mask = singles_mask_for_eval(
                    view, side=self.player_side, sample_kind=sample_kind
                )
                if mask is None:
                    raise MaskConstructionError(
                        "mask_builder_returned_none",
                        "singles mask builder returned no mask",
                        battle_format=self.battle_format,
                        force_switch=force_switch,
                    )
                return {"slot_a": mask}
            except Exception as exc:
                fault = exc if isinstance(exc, MaskConstructionError) else MaskConstructionError(
                    "mask_construction_error",
                    "singles legality mask construction failed",
                    battle_format=self.battle_format,
                    force_switch=force_switch,
                    error=repr(exc),
                )
                self.last_mask_fault = fault.as_record()
                return None
        try:
            from src.doubles.data.log_action_mask import (
                log_force_switch_slot_masks,
                log_turn_slot_mask,
            )

            if force_switch:
                mask0, mask1 = log_force_switch_slot_masks(view, self.player_side)
                masks = {"slot_a": mask0, "slot_b": mask1}
            else:
                masks = {
                    "slot_a": log_turn_slot_mask(view, self.player_side, "a"),
                    "slot_b": log_turn_slot_mask(view, self.player_side, "b"),
                }
            if not force_switch:
                self._apply_choice_lock(view, masks)
            return masks
        except Exception as exc:
            fault = MaskConstructionError(
                "mask_construction_error",
                "doubles legality mask construction failed",
                battle_format=self.battle_format,
                force_switch=force_switch,
                error=repr(exc),
            )
            self.last_mask_fault = fault.as_record()
            return None

    @property
    def ready_for_inference(self) -> bool:
        return self.last_ui_state in {"TURN_DECISION", "MOVE_SELECTION", "TARGET_SELECTION"}
