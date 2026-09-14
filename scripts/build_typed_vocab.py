#!/usr/bin/env python3
"""Build a deterministic collision-free categorical vocabulary for ablations."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poke_env.data import GenData, to_id_str

from src.core.data.typed_vocab import VOCAB_FIELDS
from src.core.data.log_tracker import _species_name
from src.core.data.roster_profile import roster_species_key


def _add(table: set[str], value: object) -> None:
    # Metadata files often store item records as dictionaries containing
    # ``name`` and usage percentages.  Never stringify a record: that creates
    # IDs such as ``nameleftoversusagepct47`` and makes the vocabulary depend
    # on an unrelated statistic.
    if isinstance(value, (dict, list, tuple, set)):
        return
    value = to_id_str(str(value or ""))
    if value:
        table.add(value)


def _walk_items(value: object, *, key: str = "", out: set[str]) -> None:
    if isinstance(value, dict):
        for child_key, child in value.items():
            normalized_key = str(child_key).casefold().replace("_", "")
            if normalized_key in {"item", "items", "itemname", "itemid"}:
                if isinstance(child, dict):
                    # Pikalytics-style rows: {name, usagePct, ...}.
                    for name_key in ("name", "id", "item", "itemId", "item_id"):
                        if name_key in child and not isinstance(child[name_key], (dict, list)):
                            _add(out, child[name_key])
                            break
                elif isinstance(child, list):
                    for item in child:
                        if isinstance(item, dict):
                            for name_key in ("name", "id", "item", "itemId", "item_id"):
                                if name_key in item and not isinstance(item[name_key], (dict, list)):
                                    _add(out, item[name_key])
                                    break
                        else:
                            _add(out, item)
                else:
                    _add(out, child)
            _walk_items(child, key=str(child_key), out=out)
    elif isinstance(value, list):
        for child in value:
            _walk_items(child, key=key, out=out)


def build_vocab(raw_logs: Path | None, metadata_roots: list[Path]) -> dict:
    tables = {field: set() for field in VOCAB_FIELDS}
    gen = GenData.from_gen(9)
    for species, entry in gen.pokedex.items():
        _add(tables["species"], species)
        for ability in (entry.get("abilities") or {}).values():
            _add(tables["ability"], ability)
    for move in gen.moves:
        _add(tables["move"], move)

    # Include Champions/meta values that are not present in poke-env's base dex.
    for root in metadata_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() == ".json":
                try:
                    _walk_items(json.loads(path.read_text(encoding="utf-8")), out=tables["item"])
                except (OSError, UnicodeError, json.JSONDecodeError):
                    pass

    # Replay logs provide authoritative custom-mod names and revealed items.
    if raw_logs and raw_logs.exists():
        for path in raw_logs.rglob("*.log"):
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for match in re.finditer(r"\|(?:switch|drag|detailschange)\|[^|]*\|([^|]+)", text):
                _add(tables["species"], roster_species_key(_species_name(match.group(1))))
            for match in re.finditer(r"\|poke\|[^|]*\|([^|]+)", text):
                _add(tables["species"], roster_species_key(_species_name(match.group(1))))
            for match in re.finditer(r"\|move\|[^|]*\|([^|]+)", text):
                _add(tables["move"], match.group(1))
            for match in re.finditer(r"\|-(?:item|enditem)\|[^|]*\|([^|]+)", text):
                _add(tables["item"], match.group(1))
            for match in re.finditer(r"\[from\] ability: ([^|\n]+)", text):
                _add(tables["ability"], match.group(1))

    fields = {
        field: {value: index for index, value in enumerate(sorted(values), start=1)}
        for field, values in tables.items()
    }
    return {
        "schema_version": 1,
        "normalization": "poke_env.to_id_str",
        "fields": fields,
        "sizes": {field: len(table) + 1 for field, table in fields.items()},
        "max_id": max((max(table.values(), default=0) for table in fields.values()), default=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument("--metadata-root", type=Path, action="append", default=[Path("teams")])
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("config/datasets/reg_mb_typed_vocab_v2.json"),
        help="Output vocabulary artifact (v2 is the clean default; pass an explicit v1 path only for legacy reproduction)",
    )
    args = parser.parse_args()
    payload = build_vocab(args.raw_logs, args.metadata_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "sizes": payload["sizes"], "max_id": payload["max_id"]}, indent=2))


if __name__ == "__main__":
    main()
