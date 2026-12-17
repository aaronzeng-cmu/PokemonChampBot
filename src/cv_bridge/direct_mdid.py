"""Load the accumulate-only Champions MdId review table."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from config.helper_paths import review_table, standalone
_TABLE_PATH = review_table("champions_mdid_review_v1.json")


@lru_cache(maxsize=1)
def reviewed_mdid_table() -> dict:
    if not _TABLE_PATH.is_file():
        if standalone():
            raise ValueError("Required reviewed ability/item data is missing; reinstall the complete helper bundle")
        return {"promotion": False, "abilities": [], "items": []}
    return json.loads(_TABLE_PATH.read_text(encoding="utf-8"))


def ability_name_candidate(md_id: int | None) -> str | None:
    if type(md_id) is not int:
        return None
    table = reviewed_mdid_table()
    if table.get("promotion") is True:
        return None
    for row in table.get("abilities") or []:
        if row.get("md_id") == md_id and isinstance(row.get("name"), str):
            return row["name"]
    return None


def item_name_candidate(md_id: int | None) -> str | None:
    if type(md_id) is not int:
        return None
    table = reviewed_mdid_table()
    if table.get("promotion") is True:
        return None
    for row in table.get("items") or []:
        if row.get("md_id") == md_id:
            if row.get("empty") is True:
                return None
            name = row.get("name")
            return name if isinstance(name, str) else None
    return None


def item_empty_reviewed(md_id: int | None) -> bool:
    if type(md_id) is not int:
        return False
    table = reviewed_mdid_table()
    if table.get("promotion") is True:
        return False
    return any(
        row.get("md_id") == md_id and row.get("empty") is True
        for row in table.get("items") or []
    )
