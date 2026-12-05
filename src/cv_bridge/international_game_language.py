"""Exact-name visible-text boundary for European and Korean game languages.

Authored grammars are fixtures, pending Champions recording validation. Unknown
sentences and nicknames remain unchanged. No fuzzy or cross-language name lookup.
"""
from __future__ import annotations

from functools import lru_cache
import json
import re
import unicodedata

from src.battle_helper.localization import RESOURCE_DIR, reverse_names
from .direct_text import plain_text


def _clean(text: str) -> str:
    return unicodedata.normalize("NFC", text).replace("’", "'").replace("\u00a0", " ")


@lru_cache(maxsize=16)
def grammar(language: str) -> dict:
    return json.loads((RESOURCE_DIR / f"game_{language.replace('-', '_')}.json").read_text(encoding="utf8"))


@lru_cache(maxsize=64)
def _names(kind: str, language: str) -> dict[str, str]:
    groups: dict[str, set[str]] = {}
    for localized, english in reverse_names(kind, language).items():
        groups.setdefault(_clean(localized), set()).add(english)
    return {key: next(iter(values)) for key, values in groups.items() if len(values) == 1}


def _subject(raw: str, language: str, spec: dict) -> str | None:
    raw = raw.strip()
    for article in spec.get("subject_articles", []):
        if raw.startswith(article):
            raw = raw[len(article):]
            break
    opponent = False
    for prefix in spec.get("opponent_prefixes", []):
        if raw.startswith(prefix):
            raw, opponent = raw[len(prefix):], True
            break
    for suffix in spec.get("opponent_suffixes", []):
        if raw.endswith(suffix):
            raw, opponent = raw[:-len(suffix)], True
            break
    name = _names("species", language).get(raw)
    if name is None:
        for prefix in spec.get("mega_prefixes", []):
            if raw.startswith(prefix):
                match = re.fullmatch(r"(.+?)(?: ?([XYZ]))?", raw[len(prefix):])
                if match and (base := _names("species", language).get(match[1])):
                    name = "Mega " + base + (" " + match[2] if match[2] else "")
                    break
    return ("The opposing " if opponent else "") + name if name else None


def _species_list(raw: str, language: str, spec: dict) -> str | None:
    pieces = re.split(spec["list_separator"], raw)
    names = [_subject(piece, language, spec) for piece in pieces]
    return " and ".join(names) if 1 <= len(names) <= 2 and all(names) else None


@lru_cache(maxsize=16)
def _patterns(language: str):
    return [(re.compile(pattern), output) for pattern, output in grammar(language)["patterns"]]


def canonical_international_text(text: str, language: str) -> str:
    spec = grammar(language)
    cleaned = _clean(plain_text(text)).strip()
    # Prompts and questions are never evidence of a completed battle action.
    if any(mark in cleaned for mark in "?？¿"):
        return text
    value = re.sub(r"\s+", " ", cleaned).strip(" ¡!！.。…")
    for section in ("fixed", "labels"):
        if value in spec[section]:
            return spec[section][value]
    for kind in ("species", "moves", "abilities", "items", "types"):
        if name := _names(kind, language).get(value):
            return name
    # Popup ownership stays separate from the exact ability/item name.
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if len(lines) == 2:
        owner = lines[0]
        ownership = re.fullmatch(spec["popup_owner"], owner)
        subject = _subject(ownership["s"], language, spec) if ownership else None
        names = {_names(kind, language).get(lines[1]) for kind in ("abilities", "items")} - {None}
        if subject and len(names) == 1:
            return f"{subject}'s\n{next(iter(names))}"
    for pattern, output in _patterns(language):
        match = pattern.fullmatch(value)
        if not match:
            continue
        fields = match.groupdict()
        valid = True
        for key, raw in list(fields.items()):
            if key in {"s", "form"}:
                resolved = _subject(raw, language, spec)
                if key == "form" and resolved and not resolved.removeprefix("The opposing ").startswith("Mega "):
                    resolved = None
            elif key == "names":
                resolved = _species_list(raw, language, spec)
            elif key in {"m", "a", "i"}:
                resolved = _names({"m": "moves", "a": "abilities", "i": "items"}[key], language).get(raw)
            else:
                continue
            if resolved is None:
                valid = False
                break
            fields[key] = resolved
        if valid:
            return output.format(**fields)
    return text


def redact_international_trainers(text: str) -> str:
    """Strip trainer slots in supported announcements, preserving native text."""
    from src.battle_helper.localization import LANGUAGES
    for language in LANGUAGES:
        if language in {"en", "zh-Hans", "zh-Hant", "ja"}:
            continue
        for pattern in grammar(language).get("trainer_redactions", []):
            text = re.sub(pattern, "[player]", text)
    return text
