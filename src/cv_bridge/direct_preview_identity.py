"""Build-bound, reviewed public preview identities; never decode guessed form IDs."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Mapping

POLICY = "preview_ui_identity_v1"
REVIEW = Path(__file__).with_name("resources") / "preview_identity_review_v1.json"
RESET_KINDS = frozenset({"integrity_failed", "sequence_gap", "overflow", "metadata",
                        "detached", "error", "agent_error", "invalid_message", "host_error"})


class PreviewIdentityCache:
    def __init__(self, review: Mapping | None = None):
        if review is None:
            try:
                review = json.loads(REVIEW.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                review = {}
        self.review = review if isinstance(review, Mapping) else {}
        self.fingerprint = ""
        self.clear()

    def clear(self):
        self.generation = None
        self.active = False
        self.used_in_battle = False
        self.forms: dict[str, str] = {}
        self.roster: list[str] = []

    def begin_battle(self):
        # First send-out may be the display's first proof of a new battle.
        if self.used_in_battle:
            self.clear()

    def consume(self, row: Mapping):
        kind = row.get("kind")
        payload = row.get("payload")
        payload = payload if isinstance(payload, Mapping) else {}
        if kind in RESET_KINDS:
            self.clear()
            if kind == "metadata":
                self.fingerprint = str(payload.get("sha256") or "")
            return
        if not str(kind).startswith("preview_identity_"):
            return
        if kind == "preview_identity_layout":
            return  # structural diagnostics are not lifecycle events
        generation = payload.get("generation")
        if payload.get("capture_policy") != POLICY or type(generation) is not int or generation < 1:
            self.clear()
            return
        if kind == "preview_identity_opened":
            self.clear()
            self.generation = generation
            self.active = True
            return
        if generation != self.generation:
            return
        if kind == "preview_identity_closed":
            self.active = False
            return
        if kind == "preview_identity_unavailable":
            # A normal close already sealed the public roster for battle. A
            # destroyed preview UI later is not a loss of that historical fact.
            if self.active:
                self.clear()
            return
        if kind != "preview_identity_candidate" or not self.active:
            return
        self.forms = {}
        self.roster = []
        if payload.get("preview_active") is not True or payload.get("settled") is not True:
            return
        rows = payload.get("rows")
        if not isinstance(rows, list) or len(rows) != 6:
            return
        if any(not isinstance(item, Mapping) or set(item) not in (
                {"slot", "personal_id", "form", "gender"},
                {"slot", "name", "personal_id", "form", "gender"})
               for item in rows):
            return
        for slot, item in enumerate(rows):
            if any(type(item[key]) is not int for key in ("slot", "personal_id", "form", "gender")):
                return
            if item["slot"] != slot:
                return
            if "name" in item and (not isinstance(item["name"], str) or not 1 <= len(item["name"]) <= 64):
                return
            if not (1 <= item["personal_id"] <= 100000 and 0 <= item["form"] <= 255 and 0 <= item["gender"] <= 255):
                return
        if (self.review.get("capture_policy") != POLICY or self.review.get("schema_version") != 1
                or not self.fingerprint or self.review.get("metadata_sha256") != self.fingerprint):
            return
        entries = self.review.get("entries", [])
        if not isinstance(entries, list):
            return
        by_key = {}
        for entry in entries:
            if not isinstance(entry, Mapping) or entry.get("visually_distinguishable") is not True or not entry.get("evidence"):
                continue
            key = tuple(entry.get(k) for k in ("personal_id", "form", "gender"))
            if any(type(value) is not int for value in key):
                continue
            # A conflicting review entry fails closed instead of taking last-win.
            if key in by_key:
                by_key[key] = None
            else:
                by_key[key] = entry
        counts = Counter(item["personal_id"] for item in rows)
        hints: dict[str, list[str]] = {}
        for item in rows:
            entry = by_key.get(tuple(item[k] for k in ("personal_id", "form", "gender")))
            if not entry:
                continue
            base, species = entry.get("base_species"), entry.get("species")
            if not all(isinstance(value, str) and value.isascii() and value.isalnum() and value == value.lower()
                       for value in (base, species)):
                continue
            self.roster.append(species)
            if counts[item["personal_id"]] == 1:
                hints.setdefault(base, []).append(species)
        self.forms = {base: values[0] for base, values in hints.items() if len(values) == 1}

    def for_stage(self, stage: str) -> dict[str, str]:
        if stage == "ended":
            self.clear()
        if stage == "battle":
            self.used_in_battle = True
        return dict(self.forms) if stage in {"preview", "battle"} else {}
