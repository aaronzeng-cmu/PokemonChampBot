"""Build the offline name catalog from PokeAPI's versioned CSV data.

Run in the PokemonChampBot environment. Official language name tables are joined
by numeric IDs; names are never inferred from another language or region.
No upstream executable code is downloaded or run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re

import requests

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="pinned 40-character upstream commit; otherwise use latest")
    args = parser.parse_args()
    revision = args.revision
    if revision is not None and not re.fullmatch(r"[0-9a-f]{40}", revision):
        parser.error("--revision must be a 40-character commit hash")
    if revision is None:
        response = requests.get("https://api.github.com/repos/PokeAPI/pokeapi/commits/master", timeout=30)
        response.raise_for_status()
        revision = response.json()["sha"]
    base = f"https://raw.githubusercontent.com/PokeAPI/pokeapi/{revision}/"
    sources = {}
    languages = {"zh-Hans": "12", "zh-Hant": "4", "ja": "11", "fr": "5",
                 "de": "6", "it": "8", "es": "7", "ko": "3", "es-419": "14"}
    catalogs = {language: {"schema_version": 1, "language": language, "revision": revision,
                          "source": "https://github.com/PokeAPI/pokeapi", "license": "BSD-3-Clause"}
                for language in languages}
    for kind, filename, id_key in (
        ("species", "pokemon_species_names", "pokemon_species_id"),
        ("moves", "move_names", "move_id"),
        ("abilities", "ability_names", "ability_id"),
        ("items", "item_names", "item_id"),
        ("types", "type_names", "type_id"),
    ):
        path = f"data/v2/csv/{filename}.csv"
        response = requests.get(base + path, timeout=30)
        response.raise_for_status()
        sources[path] = hashlib.sha256(response.content).hexdigest()
        pairs = {}
        for row in csv.DictReader(io.StringIO(response.content.decode("utf-8"))):
            if row["local_language_id"] in {"9", "1", *languages.values()}:
                pairs.setdefault(row[id_key], {})[row["local_language_id"]] = row["name"]
        for language, language_id in languages.items():
            catalogs[language][kind] = dict(sorted((p["9"], p[language_id]) for p in pairs.values()
                                                 if p.get("9") and p.get(language_id)))
        # Retain the official kana-only Japanese spellings as exact detection
        # aliases, without guessing readings or accepting ambiguous names.
        catalogs["ja"].setdefault("aliases", {})[kind] = dict(sorted(
            (p["9"], [p["1"]]) for p in pairs.values()
            if p.get("9") and p.get("11") and p.get("1") and p["1"] != p["11"]))
    output = ROOT / "src/battle_helper/resources/localization"
    output.mkdir(parents=True, exist_ok=True)
    for language, catalog in catalogs.items():
        catalog["sha256"] = sources
        (output / f"names_{language.replace('-', '_')}.json").write_text(
            json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    response = requests.get(base + "LICENSE.md", timeout=30)
    response.raise_for_status()
    (output / "PokeAPI-LICENSE.txt").write_bytes(response.content)
    print(json.dumps({"revision": revision, "languages": {
        language: {k: len(catalog[k]) for k in ("species", "moves", "abilities", "items", "types")}
        for language, catalog in catalogs.items()}}))


if __name__ == "__main__":
    main()
