from __future__ import annotations

import json

import numpy as np
import pytest

from scripts.build_typed_vocab import _walk_items
from src.core.data.perspective import MonPerspective
from src.core.data.state_tokenizer import FLAG_TERASTALLIZED, _encode_mon_token
from src.core.data.typed_vocab import load_typed_vocab, typed_token


def test_typed_vocab_is_collision_free_and_unknown_is_zero(tmp_path, monkeypatch) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(
        json.dumps({"fields": {"species": {"pikachu": 1, "eevee": 2}, "move": {"tackle": 1}, "ability": {}, "item": {}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("POKEMON_TYPED_VOCAB", str(path))
    assert typed_token("Pikachu", "species") == 1
    assert typed_token("Eevee", "species") == 2
    assert typed_token("unlisted", "species") == 0


def test_item_walker_drops_usage_metadata_objects():
    items: set[str] = set()
    _walk_items(
        {
            "items": [
                {"name": "Leftovers", "usagePct": 47.2},
                {"name": "Booster Energy", "usagePct": 12.0},
            ]
        },
        out=items,
    )
    assert items == {"leftovers", "boosterenergy"}
    assert all("usagepct" not in item for item in items)


def test_mechanics_encoding_is_opt_in_and_compact(monkeypatch) -> None:
    mon = MonPerspective(species="pikachu", terastallized=True, volatiles={"taunt"})
    baseline = _encode_mon_token(mon, role=1, is_ours=True)
    monkeypatch.setenv("POKEMON_MECHANICS_ENCODING", "1")
    enriched = _encode_mon_token(mon, role=1, is_ours=True)
    assert int(baseline[21]) != int(enriched[21])
    assert int(enriched[21]) & FLAG_TERASTALLIZED
    assert int(enriched[21]) < 4096


def test_typed_vocab_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps({"fields": {"species": {"pikachu": 1, "eevee": 1}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate IDs"):
        load_typed_vocab(str(path))
