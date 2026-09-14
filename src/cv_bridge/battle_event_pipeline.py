"""Uncertainty-aware battle-log interpretation and validation.

The live bridge historically sent a single OCR string directly through the
regex parser and into ``LiveBattleTracker``.  This module inserts a narrow,
testable boundary between perception and state mutation:

``OCR candidates -> deterministic parser -> optional local model -> validator``

The local model is deliberately a fallback.  It cannot mutate state on its own;
the caller must check ``EventDecision.should_apply`` and then explicitly commit
the event after the tracker accepts it.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np
from poke_env.data import to_id_str

from src.core.data.roster_profile import roster_species_key
from src.cv_bridge import battle_log_parser
from src.cv_bridge.event_identity import canonicalize_event_side


_EVENT_TYPES = frozenset(
    {
        "ability_item",
        "faint",
        "field_effect",
        "flavor",
        "item_lost",
        "mega_evolve",
        "move",
        "move_failure",
        "protect",
        "protect_fail",
        "sent_out",
        "side_condition",
        "stat_boost",
        "stat_copy",
        "stat_restore",
        "status",
        "switch_out",
        "terrain",
        "volatile",
        "weather",
    }
)
_SUBJECT_TYPES = frozenset(
    {
        "ability_item",
        "faint",
        "item_lost",
        "mega_evolve",
        "move",
        "move_failure",
        "protect",
        "stat_boost",
        "stat_copy",
        "stat_restore",
        "status",
        "switch_out",
        "volatile",
    }
)
_STATUS_IDS = frozenset({"", "brn", "frz", "par", "psn", "slp", "tox"})
_STAT_IDS = frozenset({"accuracy", "atk", "crit", "def", "evasion", "spa", "spd", "spe"})


@dataclass(frozen=True)
class OCRCandidate:
    """One OCR hypothesis for a displayed battle-log message."""

    text: str
    confidence: float | None = None
    source: str = "ocr"

    def to_record(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "source": self.source,
        }


@dataclass
class BattleTextObservation:
    """Evidence captured for one pass over the battle-log region."""

    candidates: list[OCRCandidate]
    state: str | None = None
    observed_at: float = field(default_factory=time.time)
    image: np.ndarray | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        confidence: float | None = None,
        source: str = "legacy_ocr",
        state: str | None = None,
    ) -> "BattleTextObservation":
        return cls(
            candidates=[OCRCandidate(text=text, confidence=confidence, source=source)],
            state=state,
        )

    @property
    def best(self) -> OCRCandidate | None:
        usable = [candidate for candidate in self.candidates if candidate.text.strip()]
        if not usable:
            return None
        return max(
            usable,
            key=lambda candidate: (
                candidate.confidence is not None,
                candidate.confidence if candidate.confidence is not None else -1.0,
                len(candidate.text),
            ),
        )

    @property
    def text(self) -> str:
        best = self.best
        return best.text.strip() if best is not None else ""

    @property
    def confidence(self) -> float | None:
        best = self.best
        return best.confidence if best is not None else None

    def to_record(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "candidates": [candidate.to_record() for candidate in self.candidates],
            "best_text": self.text,
            "best_confidence": self.confidence,
        }


@dataclass(frozen=True)
class EventContext:
    """Closed-world facts supplied to event interpreters and validators."""

    species_hints: tuple[str, ...] = ()
    move_hints: tuple[str, ...] = ()
    ally_species: tuple[str, ...] = ()
    opponent_species: tuple[str, ...] = ()
    ui_state: str | None = None

    def to_prompt_dict(self) -> dict[str, Any]:
        return {
            "ui_state": self.ui_state,
            "known_species": list(self.species_hints),
            "known_moves": list(self.move_hints),
            "our_species": list(self.ally_species),
            "opponent_species": list(self.opponent_species),
        }


@dataclass
class FallbackResult:
    event: dict[str, Any] | None
    confidence: float = 0.0
    raw_output: str | None = None
    recognized_text: str | None = None
    error: str | None = None


class EventFallback(Protocol):
    def interpret(
        self,
        observation: BattleTextObservation,
        context: EventContext,
    ) -> FallbackResult: ...


@dataclass
class EventDecision:
    """Interpretation result.  State mutation remains the caller's responsibility."""

    observation: BattleTextObservation
    refined_text: str
    event: dict[str, Any] | None
    source: str
    confidence: float
    status: str
    reason: str | None = None
    validation_errors: list[str] = field(default_factory=list)
    semantic_key: str | None = None
    model_output: str | None = None

    @property
    def should_apply(self) -> bool:
        return self.status == "accepted" and self.event is not None

    def to_record(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "confidence": self.confidence,
            "status": self.status,
            "reason": self.reason,
            "validation_errors": list(self.validation_errors),
            "semantic_key": self.semantic_key,
            "model_output": self.model_output,
        }


def _subject_id(event: dict[str, Any]) -> str:
    return to_id_str(
        str(
            event.get("target")
            or event.get("user")
            or event.get("holder")
            or ""
        )
    )


def semantic_event_key(event: dict[str, Any] | None) -> str | None:
    """Stable identity for one semantic event within a post-action window."""

    if not isinstance(event, dict) or not event.get("type"):
        return None
    ignored = {
        "_applied",
        "confidence",
        "holder_name",
        "item_name",
        "move_name",
        "name",
        "source_name",
        "species_names",
        "stone",
        "target_name",
        "user_name",
    }
    canonical: dict[str, Any] = {}
    for key, value in event.items():
        if key in ignored:
            continue
        if isinstance(value, list):
            if key == "species":
                canonical[key] = sorted(
                    roster_species_key(str(item)) for item in value
                )
            else:
                canonical[key] = sorted(str(item) for item in value)
        elif isinstance(value, str):
            if key in {"holder", "target", "user"}:
                canonical[key] = roster_species_key(value)
            else:
                canonical[key] = to_id_str(value) if key != "type" else value
        else:
            canonical[key] = value
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), default=str)


class EventValidator:
    """Reject structurally invalid or context-contradicting event candidates."""

    def validate(
        self,
        event: dict[str, Any] | None,
        context: EventContext,
        *,
        strict_context: bool,
        evidence_text: str | None = None,
    ) -> list[str]:
        if not isinstance(event, dict):
            return ["event is not an object"]
        kind = str(event.get("type") or "")
        if kind not in _EVENT_TYPES:
            return [f"unsupported event type: {kind or '<empty>'}"]

        errors: list[str] = []
        subject = _subject_id(event)
        if kind in _SUBJECT_TYPES and kind != "protect_fail" and not subject:
            errors.append(f"{kind} requires a subject")

        if kind in {"move", "move_failure"}:
            move = to_id_str(str(event.get("move") or ""))
            if not move:
                errors.append("move event requires a move")
            elif strict_context:
                vocab = battle_log_parser._load_move_vocab()
                if vocab and move not in vocab:
                    errors.append(f"unknown move: {move}")
        elif kind == "stat_boost":
            stats = [str(stat) for stat in event.get("stats") or []]
            amount = event.get("amount")
            set_to = event.get("set_to")
            if not stats or any(stat not in _STAT_IDS for stat in stats):
                errors.append("stat_boost has invalid stats")
            relative_valid = (
                set_to is None
                and isinstance(amount, int)
                and amount != 0
                and -6 <= amount <= 6
            )
            absolute_valid = (
                isinstance(set_to, int)
                and -6 <= set_to <= 6
                and isinstance(amount, int)
                and amount == 0
            )
            if not (relative_valid or absolute_valid):
                errors.append("stat_boost amount must be a non-zero integer from -6 to 6")
        elif kind == "stat_copy":
            source = to_id_str(str(event.get("source") or ""))
            if not source:
                errors.append("stat_copy requires a source")
        elif kind == "status":
            status = str(event.get("status") or "")
            if status not in _STATUS_IDS:
                errors.append(f"invalid status: {status or '<empty>'}")
            elif not status and strict_context:
                low = (evidence_text or "").lower()
                clear_anchors = (
                    "thawed",
                    "woke up",
                    "cured",
                    "no longer",
                    "melted the ice",
                )
                if not any(anchor in low for anchor in clear_anchors):
                    errors.append("empty status requires explicit recovery text")
        elif kind == "sent_out":
            species = [to_id_str(str(item)) for item in event.get("species") or []]
            if not species or len(species) > 2:
                errors.append("sent_out requires one or two species")
            elif strict_context:
                known = {roster_species_key(item) for item in context.species_hints}
                if known:
                    unknown = [
                        item for item in species
                        if roster_species_key(item) not in known
                    ]
                    if unknown:
                        errors.append(f"sent_out species outside known roster: {unknown}")
                allies = {roster_species_key(item) for item in context.ally_species}
                opponents = {
                    roster_species_key(item) for item in context.opponent_species
                }
                claimed_opponent = bool(event.get("is_opponent", False))
                claimed_roster = opponents if claimed_opponent else allies
                other_roster = allies if claimed_opponent else opponents
                wrong_side = [
                    item for item in species
                    if roster_species_key(item) in other_roster
                    and roster_species_key(item) not in claimed_roster
                ]
                if wrong_side:
                    errors.append(f"sent_out species on wrong side: {wrong_side}")

                evidence_id = to_id_str(evidence_text or "")
                mentioned = {
                    roster_species_key(item)
                    for item in context.species_hints
                    if to_id_str(item) and to_id_str(item) in evidence_id
                }
                proposed = {roster_species_key(item) for item in species}
                missing = sorted(mentioned - proposed)
                if missing:
                    errors.append(f"sent_out omitted visible species: {missing}")
                if len(species) == 1 and re.search(
                    r"\b(?:and|&nd|ad)\s+[a-z]{4,}",
                    (evidence_text or "").lower(),
                ):
                    errors.append("sent_out omitted a visible second species")
        elif kind == "weather":
            weather = to_id_str(str(event.get("weather") or ""))
            if "weather" not in event or weather not in {"", "hail", "raindance", "sandstorm", "snowscape", "sunnyday"}:
                errors.append(f"unsupported weather: {weather or '<clear>'}")
        elif kind == "terrain":
            terrain = to_id_str(str(event.get("terrain") or ""))
            if terrain not in {"electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"}:
                errors.append(f"unsupported terrain: {terrain or '<empty>'}")
        elif kind == "field_effect":
            effect = to_id_str(str(event.get("effect") or ""))
            if effect not in {"trickroom"}:
                errors.append(f"unsupported field effect: {effect or '<empty>'}")
        elif kind == "side_condition":
            condition = to_id_str(str(event.get("condition") or ""))
            if condition not in {
                "auroraveil",
                "lightscreen",
                "reflect",
                "safeguard",
                "tailwind",
                "toxicspikes",
            }:
                errors.append(f"unsupported side condition: {condition or '<empty>'}")
        elif kind == "volatile" and not event.get("volatile"):
            errors.append("volatile event requires volatile")
        elif kind == "ability_item":
            if not event.get("holder") or not event.get("name_id"):
                errors.append("ability_item requires holder and name_id")

        if strict_context and evidence_text:
            low = evidence_text.lower()
            evidence_rules: dict[str, tuple[str, ...]] = {
                "ability_item": ("'s", "ability", "berry", "leftovers", "item"),
                "faint": ("faint",),
                "field_effect": ("dimension", "trick room"),
                "item_lost": ("knocked off", "hung on using", "used up"),
                "mega_evolve": ("mega", "omni ring", "reacting"),
                "move": (" used ", " use "),
                "move_failure": (
                    "can't use",
                    "cannot use",
                    "couldn't use",
                    "could not use",
                    "failed to use",
                ),
                "protect": ("protect",),
                "protect_fail": ("failed", "couldn't", "could not"),
                "sent_out": ("sent out", "sentout", "go!", "gol "),
                "side_condition": (
                    "side",
                    "team",
                    "tailwind",
                    "reflect",
                    "light screen",
                    "aurora veil",
                    "toxic spikes",
                    "safeguard",
                ),
                "stat_boost": (" rose", " fell", "higher", "lower"),
                "stat_copy": ("copied", "stat changes"),
                "stat_restore": ("stats to normal", "stat to normal", "white herb"),
                "status": (
                    "burn",
                    "frozen",
                    "paraly",
                    "poison",
                    "asleep",
                    "thawed",
                    "woke up",
                    "cured",
                    "no longer",
                ),
                "switch_out": ("withdrew", "went back", "come back"),
                "terrain": ("terrain",),
                "volatile": (
                    "taunt",
                    "encore",
                    "disable",
                    "disabled",
                    "infestation",
                    "vanished",
                    "flew",
                    "burrowed",
                    "underwater",
                ),
                "weather": ("weather", "sun", "rain", "sandstorm", "snow", "hail"),
            }
            anchors = evidence_rules.get(kind)
            if anchors and not any(anchor in low for anchor in anchors):
                errors.append(f"text has no evidence anchor for {kind}")
            if kind == "sent_out" and re.match(r"^\s*go[!l\s]", low):
                if event.get("is_opponent", False):
                    errors.append("Go! announcement cannot be marked as opponent")

        if strict_context and subject:
            known = {to_id_str(item) for item in context.species_hints}
            if known and subject not in known:
                errors.append(f"subject outside known battle roster: {subject}")
            allies = {to_id_str(item) for item in context.ally_species}
            opponents = {to_id_str(item) for item in context.opponent_species}
            claimed_opponent = bool(event.get("is_opponent", False))
            if subject in allies and subject not in opponents and claimed_opponent:
                errors.append(f"our species marked as opponent: {subject}")
            if subject in opponents and subject not in allies and not claimed_opponent:
                errors.append(f"opponent species marked as ours: {subject}")
            if kind == "stat_copy":
                source = to_id_str(str(event.get("source") or ""))
                if known and source not in known:
                    errors.append(f"stat_copy source outside known battle roster: {source}")
        return errors


class LocalModelEventFallback:
    """Schema-constrained local LM Studio fallback for unparsed observations."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:1234/v1",
        timeout: float = 3.0,
        include_image: bool = False,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = max(0.1, float(timeout))
        self.include_image = include_image
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self.base_url,
                api_key=os.environ.get("LOCAL_EVENT_API_KEY", "lm-studio"),
                timeout=self.timeout,
                max_retries=0,
            )
        return self._client

    @staticmethod
    def _response_schema() -> dict[str, Any]:
        event_types = sorted(_EVENT_TYPES | {"no_state_change", "unknown"})
        properties: dict[str, Any] = {
            "event_type": {"type": "string", "enum": event_types},
            "recognized_text": {"type": "string"},
            "subject": {"type": "string"},
            "source": {"type": "string"},
            "is_opponent": {"type": "boolean"},
            "move": {"type": "string"},
            "stats": {"type": "array", "items": {"type": "string", "enum": sorted(_STAT_IDS)}},
            "amount": {"type": "integer", "minimum": -6, "maximum": 6},
            "status": {"type": "string"},
            "weather": {"type": "string"},
            "terrain": {"type": "string"},
            "effect": {"type": "string"},
            "condition": {"type": "string"},
            "volatile": {"type": "string"},
            "active": {"type": "boolean"},
            "species": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
            "subtype": {"type": "string"},
            "name": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        }
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "pokemon_battle_event",
                "strict": True,
                "schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": properties,
                    "required": list(properties),
                },
            },
        }

    @staticmethod
    def _event_from_model(data: dict[str, Any]) -> dict[str, Any] | None:
        kind = str(data.get("event_type") or "")
        if kind in {"", "unknown", "no_state_change"}:
            return None
        subject_name = str(data.get("subject") or "").strip()
        subject = to_id_str(subject_name)
        event: dict[str, Any] = {"type": kind}
        sided_kinds = _SUBJECT_TYPES | {
            "ability_item",
            "protect_fail",
            "sent_out",
            "side_condition",
            "switch_out",
        }
        if kind in sided_kinds:
            event["is_opponent"] = bool(data.get("is_opponent", False))
        if kind in {"move", "move_failure"}:
            event.update(
                user=subject,
                user_name=subject_name,
                move=to_id_str(str(data.get("move") or "")),
                move_name=str(data.get("move") or "").strip(),
            )
        elif kind in {
            "faint",
            "item_lost",
            "mega_evolve",
            "protect",
            "stat_boost",
            "stat_copy",
            "stat_restore",
            "status",
            "switch_out",
            "volatile",
        }:
            event.update(target=subject, target_name=subject_name)
        elif kind == "ability_item":
            name = str(data.get("name") or "").strip()
            event.update(
                holder=subject,
                holder_name=subject_name,
                subtype=str(data.get("subtype") or "item"),
                name=name,
                name_id=to_id_str(name),
            )
        if kind == "stat_boost":
            event.update(stats=list(data.get("stats") or []), amount=int(data.get("amount") or 0))
        elif kind == "stat_copy":
            source_name = str(data.get("source") or "").strip()
            event.update(source=to_id_str(source_name), source_name=source_name)
        elif kind == "status":
            event["status"] = to_id_str(str(data.get("status") or ""))
        elif kind == "weather":
            event["weather"] = to_id_str(str(data.get("weather") or ""))
        elif kind == "terrain":
            event["terrain"] = to_id_str(str(data.get("terrain") or ""))
        elif kind == "field_effect":
            event.update(effect=to_id_str(str(data.get("effect") or "")), active=bool(data.get("active", True)))
        elif kind == "side_condition":
            event.update(condition=to_id_str(str(data.get("condition") or "")), active=bool(data.get("active", True)))
        elif kind == "volatile":
            event.update(volatile=to_id_str(str(data.get("volatile") or "")), active=bool(data.get("active", True)))
        elif kind == "sent_out":
            names = [str(item).strip() for item in data.get("species") or [] if str(item).strip()]
            event.update(species=[to_id_str(item) for item in names], species_names=names)
        elif kind == "flavor":
            event["kind"] = "llm_informational"
        return event

    @staticmethod
    def _image_data_url(image: np.ndarray) -> str | None:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return None
        payload = base64.b64encode(encoded.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{payload}"

    def interpret(
        self,
        observation: BattleTextObservation,
        context: EventContext,
    ) -> FallbackResult:
        prompt = {
            "ocr_candidates": [candidate.to_record() for candidate in observation.candidates],
            "battle_context": context.to_prompt_dict(),
            "event_contracts": {
                "sent_out": "one or two Pokemon enter battle in a Go!/sent out announcement",
                "move": "a named Pokemon explicitly uses a named move",
                "move_failure": "a named Pokemon is explicitly prevented from using a named move",
                "stat_boost": "a named Pokemon's stat stage rises or falls",
                "stat_copy": "a named Pokemon copies every current stat stage from another named Pokemon",
                "stat_restore": "a named Pokemon's lowered stat stages return to normal",
                "status": "a named Pokemon gains a major status or explicitly recovers from one",
                "faint": "a named Pokemon faints",
                "weather": "sun, rain, sandstorm, snow/hail starts or ends",
                "terrain": "electric, grassy, misty, or psychic terrain starts",
                "side_condition": "Tailwind, a screen, Toxic Spikes, or Safeguard starts or ends on a side",
                "switch_out": "a named Pokemon explicitly withdraws or goes back to its trainer",
                "field_effect": "Trick Room starts or ends",
                "ability_item": "the holder and ability/item name are revealed",
                "volatile": "a named Pokemon gains or loses a temporary tracked condition",
                "protect": "a named Pokemon protects itself",
                "protect_fail": "a protection attempt explicitly fails",
                "mega_evolve": "a named Pokemon Mega Evolves",
                "item_lost": "a named Pokemon explicitly loses its held item to Knock Off",
                "no_state_change": "none of the tracked contracts applies",
                "unknown": "the evidence is too damaged or contradictory to decide",
            },
            "rules": [
                "Interpret exactly one displayed Pokemon Champions battle message.",
                "Use only facts visible in the candidates/image and supplied context.",
                "Return unknown when the evidence is unreadable or contradictory.",
                "Choose no_state_change only when none of the other event contracts applies.",
                "Treat a likely OCR-corrupted Go! introduction as sent_out when its species match known_species.",
                "Use Showdown-style ids for status/weather/terrain/effect/volatile fields.",
                "Put only a species name in subject/species; put side information only in is_opponent.",
                "A move requires an explicit use/used message; effectiveness, damage, healing, and battle outcomes are no_state_change.",
                "A blocked move such as `can't use` is move_failure, not move; do not claim it executed.",
                "For an explicit status recovery such as thawing or waking up, use status with an empty status value.",
                "Use ability_item only when the text reveals the holder and the ability or item name.",
            ],
        }
        user_content: Any = json.dumps(prompt, separators=(",", ":"))
        if self.include_image and observation.image is not None:
            data_url = self._image_data_url(observation.image)
            if data_url:
                user_content = [
                    {"type": "text", "text": user_content},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]
        try:
            response = self._get_client().chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a conservative Pokemon battle-log event extractor. "
                            "Never guess an entity or event that is not supported by the evidence."
                        ),
                    },
                    {"role": "user", "content": user_content},
                ],
                response_format=self._response_schema(),
                temperature=0.0,
                max_tokens=180,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            content = response.choices[0].message.content or "{}"
            data = json.loads(content)
            return FallbackResult(
                event=self._event_from_model(data),
                confidence=float(data.get("confidence") or 0.0),
                raw_output=content,
                recognized_text=str(data.get("recognized_text") or "") or None,
            )
        except Exception as exc:
            return FallbackResult(event=None, error=repr(exc))


class BattleEventPipeline:
    """Coordinate deterministic parsing, optional fallback, and safe de-dup."""

    def __init__(
        self,
        *,
        fallback: EventFallback | None = None,
        apply_fallback: bool = False,
        fallback_min_confidence: float = 0.80,
        validator: EventValidator | None = None,
    ) -> None:
        self.fallback = fallback
        self.apply_fallback = apply_fallback
        self.fallback_min_confidence = float(fallback_min_confidence)
        self.validator = validator or EventValidator()
        self._committed_keys: set[str] = set()

    def reset_window(self) -> None:
        self._committed_keys.clear()

    def commit(self, decision: EventDecision) -> None:
        """Mark an event as applied only after the tracker accepts it."""

        if decision.semantic_key:
            self._committed_keys.add(decision.semantic_key)

    def interpret(
        self,
        observation: BattleTextObservation,
        context: EventContext,
    ) -> EventDecision:
        text = observation.text
        refined = battle_log_parser.refine_ocr_log_text(
            text,
            species_hints=context.species_hints,
            move_hints=context.move_hints,
        )
        event = battle_log_parser.parse_string(
            text,
            species_hints=context.species_hints,
            move_hints=context.move_hints,
        )
        source = "deterministic"
        confidence = observation.confidence if observation.confidence is not None else 1.0
        model_output: str | None = None

        if event is None and self.fallback is not None:
            fallback_observation = observation
            if refined and all(
                refined != candidate.text.strip()
                for candidate in observation.candidates
            ):
                fallback_observation = BattleTextObservation(
                    candidates=[
                        *observation.candidates,
                        OCRCandidate(
                            text=refined,
                            confidence=observation.confidence,
                            source="deterministic_refinement",
                        ),
                    ],
                    state=observation.state,
                    observed_at=observation.observed_at,
                    image=observation.image,
                )
            result = self.fallback.interpret(fallback_observation, context)
            event = result.event
            confidence = result.confidence
            model_output = result.raw_output
            source = "local_model"
            if result.recognized_text:
                refined = result.recognized_text
            if result.error:
                return EventDecision(
                    observation=observation,
                    refined_text=refined,
                    event=None,
                    source=source,
                    confidence=0.0,
                    status="fallback_error",
                    reason=result.error,
                )

        if event is None:
            return EventDecision(
                observation=observation,
                refined_text=refined,
                event=None,
                source=source,
                confidence=confidence,
                status="unparsed",
                reason="no event candidate",
                model_output=model_output,
            )

        if source == "deterministic":
            event = canonicalize_event_side(
                event,
                ally_species=context.ally_species,
                opponent_species=context.opponent_species,
            )
        errors = self.validator.validate(
            event,
            context,
            strict_context=source == "local_model",
            evidence_text=text,
        )
        key = semantic_event_key(event)
        if errors:
            return EventDecision(
                observation=observation,
                refined_text=refined,
                event=event,
                source=source,
                confidence=confidence,
                status="rejected",
                reason="validation failed",
                validation_errors=errors,
                semantic_key=key,
                model_output=model_output,
            )
        if key and key in self._committed_keys:
            return EventDecision(
                observation=observation,
                refined_text=refined,
                event=event,
                source=source,
                confidence=confidence,
                status="duplicate",
                reason="semantic event already applied in this action window",
                semantic_key=key,
                model_output=model_output,
            )
        if source == "local_model" and confidence < self.fallback_min_confidence:
            return EventDecision(
                observation=observation,
                refined_text=refined,
                event=event,
                source=source,
                confidence=confidence,
                status="rejected",
                reason=f"fallback confidence below {self.fallback_min_confidence:.2f}",
                semantic_key=key,
                model_output=model_output,
            )
        if source == "local_model" and not self.apply_fallback:
            return EventDecision(
                observation=observation,
                refined_text=refined,
                event=event,
                source=source,
                confidence=confidence,
                status="shadow",
                reason="local-model application is disabled",
                semantic_key=key,
                model_output=model_output,
            )
        return EventDecision(
            observation=observation,
            refined_text=refined,
            event=event,
            source=source,
            confidence=confidence,
            status="accepted",
            semantic_key=key,
            model_output=model_output,
        )
