"""Shared, Qt-free language preference and offline display-name tables.

Engine IDs, team pastes, native identity tuples and regulation IDs stay canonical.
The UI language and the language of visible game text use this one preference.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

LANGUAGES = {"en": "English", "zh-Hans": "简体中文", "zh-Hant": "繁體中文", "ja": "日本語",
             "fr": "Français", "de": "Deutsch", "it": "Italiano", "es": "Español (España)",
             "ko": "한국어", "es-419": "Español (Latinoamérica)"}
RESOURCE_DIR = Path(__file__).resolve().parent / "resources" / "localization"


def validate_language(language: str) -> str:
    if not isinstance(language, str) or language not in LANGUAGES:
        raise ValueError(f"Unsupported helper language: {language}")
    return language


def saved_language() -> str:
    from config.helper_paths import user_root
    from .hosted import read_json
    try:
        prefs = read_json(user_root() / "desktop.json", 16384)
    except (OSError, ValueError):
        return "en"
    language = prefs.get("language") if isinstance(prefs, dict) else None
    return language if isinstance(language, str) and language in LANGUAGES else "en"


def save_language(language: str) -> None:
    from config.helper_paths import user_root
    from .hosted import atomic_json, read_json
    validate_language(language)
    path = user_root() / "desktop.json"
    try:
        prefs = read_json(path, 16384)
    except (OSError, ValueError):
        prefs = {}
    if not isinstance(prefs, dict):
        prefs = {}
    prefs["language"] = language
    atomic_json(path, prefs)


@lru_cache(maxsize=16)
def name_catalog(language: str = "zh-Hans") -> dict:
    validate_language(language)
    if language == "en":
        raise ValueError("English names are already canonical")
    filename = f"names_{language.replace('-', '_')}.json"
    return json.loads((RESOURCE_DIR / filename).read_text(encoding="utf-8"))


@lru_cache(maxsize=64)
def reverse_names(kind: str, language: str = "zh-Hans") -> dict[str, str]:
    """Only exact, unambiguous localized names can become canonical names."""
    groups: dict[str, list[str]] = {}
    catalog = name_catalog(language)
    for english, localized in catalog[kind].items():
        for name in {localized, *catalog.get("aliases", {}).get(kind, {}).get(english, [])}:
            groups.setdefault(name, []).append(english)
    return {name: values[0] for name, values in groups.items() if len(values) == 1}


def canonical_name(text: str, kind: str, language: str = "en") -> str:
    validate_language(language)
    return reverse_names(kind, language).get(text, text) if language != "en" else text


@lru_cache(maxsize=16)
def _display_names(language: str) -> tuple[dict[str, str], re.Pattern]:
    mapping = {}
    for kind in ("species", "moves", "abilities", "items", "types"):
        mapping.update(name_catalog(language)[kind])
    # Keep forms explicit. A base-species name never implies a regional/sex form.
    forms = {
        "zh-Hans": {"Alola": "阿罗拉", "Hisui": "洗翠", "Galar": "伽勒尔", "Paldea": "帕底亚",
                    "Mega": "超级", "Female": "雌性", "Male": "雄性"},
        "zh-Hant": {"Alola": "阿羅拉", "Hisui": "洗翠", "Galar": "伽勒爾", "Paldea": "帕底亞",
                    "Mega": "超級", "Female": "雌性", "Male": "雄性"},
        "ja": {"Alola": "アローラ", "Hisui": "ヒスイ", "Galar": "ガラル", "Paldea": "パルデア",
               "Mega": "メガ", "Female": "メス", "Male": "オス"},
        "fr": {"Alola": "Alola", "Hisui": "Hisui", "Galar": "Galar", "Paldea": "Paldea",
               "Mega": "Méga", "Female": "Femelle", "Male": "Mâle"},
        "de": {"Alola": "Alola", "Hisui": "Hisui", "Galar": "Galar", "Paldea": "Paldea",
               "Mega": "Mega", "Female": "Weiblich", "Male": "Männlich"},
        "it": {"Alola": "Alola", "Hisui": "Hisui", "Galar": "Galar", "Paldea": "Paldea",
               "Mega": "Mega", "Female": "Femmina", "Male": "Maschio"},
        "es": {"Alola": "Alola", "Hisui": "Hisui", "Galar": "Galar", "Paldea": "Paldea",
               "Mega": "Mega", "Female": "Hembra", "Male": "Macho"},
        "ko": {"Alola": "알로라", "Hisui": "히스이", "Galar": "가라르", "Paldea": "팔데아",
               "Mega": "메가", "Female": "암컷", "Male": "수컷"},
        "es-419": {"Alola": "Alola", "Hisui": "Hisui", "Galar": "Galar", "Paldea": "Paldea",
                   "Mega": "Mega", "Female": "Hembra", "Male": "Macho"},
    }
    mapping.update(forms[language])
    pattern = re.compile(r"(?<![\w/\\])(?:" + "|".join(re.escape(n) for n in
                         sorted(mapping, key=len, reverse=True)) + r")(?![\w/\\])")
    return mapping, pattern


def localize_names(text: str, language: str) -> str:
    validate_language(language)
    if language == "en":
        return text
    mapping, pattern = _display_names(language)
    return pattern.sub(lambda m: mapping[m[0]], text)
