from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.scrape_replays import (
    _set_and_validate_manifest_format,
    _write_json_atomic,
)
from config.regulation import REGULATION, Regulation
from config.settings import BATTLE_FORMAT


def test_atomic_manifest_write(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    _write_json_atomic(path, {"saved": 3})
    assert json.loads(path.read_text(encoding="utf-8")) == {"saved": 3}
    assert not (tmp_path / "manifest.json.tmp").exists()


def test_manifest_rejects_mixed_battle_formats() -> None:
    other = Regulation(code="MB" if REGULATION.code != "MB" else "MA").doubles_format
    manifest = {"battle_format": BATTLE_FORMAT}
    with pytest.raises(ValueError, match="different --out"):
        _set_and_validate_manifest_format(manifest, other)


def test_legacy_manifest_gets_lineage_fields() -> None:
    manifest: dict = {"entries": [], "stats": {}}
    _set_and_validate_manifest_format(manifest, BATTLE_FORMAT)
    assert manifest["schema_version"] == 2
    assert manifest["battle_format"] == BATTLE_FORMAT
