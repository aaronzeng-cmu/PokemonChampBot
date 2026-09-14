"""Reconcile current HUD evidence before allowing a model-state update.

This layer never manufactures a subtitle. It authorizes narrowly corroborated
identity corrections, preserves provenance, and keeps unresolved fields out of
the encoder rather than treating an old value as a fresh observation.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

from src.core.data.roster_profile import roster_species_key


@dataclass
class Candidate:
    value: str
    first_seen_s: float
    frames: set[int] = field(default_factory=set)


class BoardReconciler:
    def __init__(self, *, confirmation_frames: int = 2, deadline_s: float = 5.0):
        self.confirmation_frames = confirmation_frames
        self.deadline_s = deadline_s
        self.candidates: dict[str, Candidate] = {}
        self.evidence: dict[str, dict[str, Any]] = {}
        self.history_gap = False

    def reset(self) -> None:
        self.candidates.clear()
        self.evidence.clear()
        self.history_gap = False

    def note_gap(self) -> None:
        # HUD cannot reconstruct missed stat/weather/item subtitles. A new battle
        # is the only general repair available without a game-state API.
        self.history_gap = True

    @staticmethod
    def normalize_established_hud(tracker: Any, data: dict[str, Any]) -> dict[str, Any]:
        accepted = copy.deepcopy(data)
        # A transformed sprite may be outside the CNN's useful classes. Preserve
        # an established own occupant only when its independent nameplate and
        # exact profile HP agree; never use this to infer a new replacement.
        for suffix in ("a", "b"):
            key, slot = f"player_slot_{suffix}", f"{tracker.player_side}{suffix}"
            row = accepted.get(key) or {}
            mon = tracker.state.mons.get(slot)
            if not mon or not mon.active or mon.fainted or slot in tracker._pending_replacement_slots:
                continue
            old = roster_species_key(mon.species)
            profile = tracker._known_team.get(old) or {}
            if (float(row.get("species_confidence") or 0) < 0.8
                    and roster_species_key(str(row.get("name") or "")) == old
                    and profile.get("max_hp") and row.get("max_hp") == profile["max_hp"]
                    and row.get("hp_bar_present") is True and float(row.get("hp_confidence") or 0) >= 0.85
                    and BoardReconciler._valid_hp(row) and float(row.get("hp") or 0) > 0):
                row["species_id"] = mon.species
                row["identity_source"] = "established_nameplate_and_profile_hp"
        return accepted

    def reconcile(self, tracker: Any, data: dict[str, Any], *, frame_id: int,
                  observed_at_s: float) -> tuple[dict[str, Any], dict[str, Any]]:
        accepted = self.normalize_established_hud(tracker, data)
        evidence_data = accepted
        pending, corrections = [], []
        blocked_slots: set[str] = set()
        side_rows: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}
        for side, prefix in ((tracker.player_side, "player"), (tracker.opponent_side, "opp")):
            side_rows[side] = []
            for suffix in ("a", "b") if tracker.battle_format == "doubles" else ("a",):
                key, slot = f"{prefix}_slot_{suffix}", f"{side}{suffix}"
                row = evidence_data.get(key) or {}
                side_rows[side].append((key, slot, row))
            values = [roster_species_key(str(row.get("species_id") or ""))
                      for _, _, row in side_rows[side] if row.get("hp_bar_present") is not False]
            duplicates = {v for v in values if v and v != "unknown" and values.count(v) > 1}
            for _, slot, row in side_rows[side]:
                if roster_species_key(str(row.get("species_id") or "")) in duplicates:
                    blocked_slots.add(slot)

        for side, rows in side_rows.items():
            for key, slot, row in rows:
                mon = tracker.state.mons.get(slot)
                old = roster_species_key(mon.species) if mon and mon.species else ""
                value = roster_species_key(str(row.get("species_id") or ""))
                value = "" if value == "unknown" else value
                confidence = float(row.get("species_confidence") or 0)
                hp_confidence = float(row.get("hp_confidence") or 0)
                hp = row.get("hp") if row.get("hp") is not None else row.get("hp_percent")
                self.evidence[slot] = {
                    "frame_id": frame_id, "observed_at_s": observed_at_s,
                    "observed_species": (data.get(key) or {}).get("species_id"), "accepted_species": old or None,
                    "species_confidence": confidence, "hp_confidence": hp_confidence,
                    "hp": hp, "source": row.get("identity_source", "command_hud"),
                }
                reason = None
                if slot in blocked_slots:
                    reason = "duplicate_identity"
                elif row and row.get("hp_bar_present") is False and mon and mon.active and not mon.fainted:
                    candidate = self.candidates.get(slot)
                    if candidate is None or candidate.value != "empty":
                        candidate = Candidate("empty", observed_at_s)
                        self.candidates[slot] = candidate
                    candidate.frames.add(frame_id)
                    if observed_at_s - candidate.first_seen_s > self.deadline_s:
                        reason = "empty_slot_recovery_deadline"
                    elif len(candidate.frames) < self.confirmation_frames or mon.focus_sash_survived:
                        reason = "awaiting_empty_slot_confirmation"
                    else:
                        accepted[key].update(species_id=old, hp=0, max_hp=mon.max_hp)
                        self.candidates.pop(slot, None)
                elif row and row.get("hp_bar_present") is False:
                    # An already empty/fainted slot has no sprite identity to
                    # reconcile. Background pixels must not become a replacement.
                    accepted.pop(key, None)
                    self.candidates.pop(slot, None)
                elif not row:
                    if mon and mon.active and not mon.fainted:
                        reason = "missing_active_evidence"
                elif row.get("hp_bar_present") is not False and not value:
                    reason = "unknown_identity"
                elif row.get("hp_bar_present") is True and hp is None:
                    reason = "unknown_hp"
                elif row.get("hp_bar_present") is True and not self._valid_hp(row):
                    reason = "invalid_hp"
                elif row.get("hp_bar_present") is True and "hp_confidence" in row and hp_confidence < 0.80:
                    reason = "uncertain_hp"
                elif mon and mon.fainted and value == old and row.get("hp_bar_present") is True:
                    reason = "fainted_identity_conflict"
                elif value and value != old:
                    known = (set(tracker.known_team_species) if side == tracker.player_side
                             else set(tracker.enemy_species))
                    known = {roster_species_key(s) for s in known}
                    fainted = any(m.fainted and roster_species_key(m.species) == value
                                  for k, m in tracker._mon_memory.items() if k.startswith(f"{side}:"))
                    fainted |= any(m.fainted and roster_species_key(m.species) == value
                                   for k, m in tracker.state.mons.items() if k.startswith(side))
                    profile = tracker._known_team.get(value) or {}
                    positive = hp is not None and float(hp) > 0 and row.get("hp_bar_present") is True
                    exact_own_hp = bool(side == tracker.player_side and profile.get("max_hp")
                                        and row.get("max_hp") == profile["max_hp"])
                    margin_ok = row.get("species_margin") is None or float(row["species_margin"]) >= 0.15
                    strong = positive and confidence >= 0.90 and margin_ok and (hp_confidence >= 0.80 or exact_own_hp)
                    brought = {roster_species_key(s) for s in tracker.brought_ally}
                    allowed = value in known and not fainted and (side != tracker.player_side or not brought or value in brought)
                    # Keep explicit log-established initial identities compatible;
                    # recovering an existing physical occupant needs independent reads.
                    if not allowed or not strong:
                        reason = "uncorroborated_identity"
                        self.candidates.pop(slot, None)
                    else:
                        candidate = self.candidates.get(slot)
                        if candidate is None or candidate.value != value:
                            candidate = Candidate(value, observed_at_s)
                            self.candidates[slot] = candidate
                        candidate.frames.add(frame_id)
                        if observed_at_s - candidate.first_seen_s > self.deadline_s:
                            reason = "identity_recovery_deadline"
                        elif len(candidate.frames) >= self.confirmation_frames:
                            # The tracker still applies switch memory/volatile resets.
                            # This marker cannot revive a previously fainted species:
                            # that exclusion is checked above against battle memory.
                            accepted[key]["strong_positive_hud"] = True
                            corrections.append({"slot": slot, "previous": old, "species": value,
                                                "frame_ids": sorted(candidate.frames)})
                            self.candidates.pop(slot, None)
                            self.evidence[slot]["accepted_species"] = value
                        else:
                            reason = "awaiting_identity_confirmation"
                else:
                    self.candidates.pop(slot, None)
                if reason:
                    candidate = self.candidates.get(slot)
                    expired = candidate is not None and observed_at_s - candidate.first_seen_s > self.deadline_s
                    pending.append({"slot": slot, "reason": reason, "expired": expired})
                    # Do not pair a new Pokemon's HP with the old Pokemon's identity.
                    accepted.pop(key, None)
                self.evidence[slot]["status"] = reason or "accepted"
        if self.history_gap:
            pending.append({"slot": None, "reason": "event_history_gap", "expired": True})
        return accepted, {
            "status": "unresolved" if any(p["expired"] for p in pending) else "awaiting" if pending else "ready",
            "pending": pending, "corrections": corrections,
            "evidence": copy.deepcopy(self.evidence), "history_complete": not self.history_gap,
        }

    @staticmethod
    def _valid_hp(row: dict[str, Any]) -> bool:
        try:
            exact = row.get("hp") is not None
            hp = float(row["hp"] if exact else row.get("hp_percent"))
            maximum = float(row.get("max_hp") or 0) if exact else 100.0
            return math.isfinite(hp) and math.isfinite(maximum) and maximum > 0 and 0 <= hp <= maximum
        except (TypeError, ValueError):
            return False
