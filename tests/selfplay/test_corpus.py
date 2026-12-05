from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.doubles.selfplay.corpus import (
    assert_no_leakage, corpus_manifest, fetch_originals, group_and_split,
    load_corpus_manifest, verify_engine_manifest,
)
from src.doubles.selfplay.provenance import digest, file_hash, write_json


def team(name, roster, *, split=None, source=None):
    sets = []
    for species in roster:
        s = {"species": species, "item": species, "ability": "ability", "moves": ["protect"],
             "nature": "bold", "gender": "", "level": 50, "stat_system": "champions_points",
             "points": {"hp": 32, "atk": 0, "def": 32, "spa": 0, "spd": 2, "spe": 0},
             "ivs": {k: 31 for k in ("hp", "atk", "def", "spa", "spd", "spe")}, "tera_type": ""}
        core = {k: s[k] for k in ("species", "item", "ability", "moves")}
        sets.append({**s, "semantic_set_id": digest(s), "core_id": digest(core), "stats": {"hp": 100},
                     "independently_calculated_stats": {"hp": 100}})
    return {"semantic_team_id": digest(sorted(s["semantic_set_id"] for s in sets)), "sets": sets,
            "sources": [{"source_url": source or name, "parent_split": split, "parent_family_id": None}], "tags": []}


def test_spread_variants_and_five_core_variants_are_sealed_together():
    a = team("a", list("abcdef"), split="train")
    b = team("b", list("abcdeg"), split="holdout")
    c = team("c", list("abcdgh"))
    rows, summary = group_and_split([a,b,c], seed=1, fractions={"train":.8,"development":.1,"final":.1})
    assert len({t["family_id"] for t in rows}) == 1
    assert {t["split"] for t in rows} == {"final"}
    assert summary["merged_parent_split_conflicts"] == 1


def test_roster_identity_groups_changed_sets_without_equating_species_order():
    a = team("a", list("abcdef"), split="validation")
    b = team("b", list("fedcba"))
    b["sets"][0]["core_id"] = "changed-core"
    rows, _ = group_and_split([a,b], seed=1, fractions={"train":.8,"development":.1,"final":.1})
    assert rows[0]["family_id"] == rows[1]["family_id"]
    assert {t["split"] for t in rows} == {"development"}


def test_duplicate_source_never_crosses_splits():
    a = team("a", list("abcdef"), split="validation", source="same-url")
    b = team("b", list("ghijkl"), split="train", source="same-url")
    rows, _ = group_and_split([a,b], seed=1, fractions={"train":.8,"development":.1,"final":.1})
    assert {t["split"] for t in rows} == {"development"}
    rows[1]["split"] = "train"
    with pytest.raises(ValueError, match="leakage|sealed"):
        assert_no_leakage(rows)


def test_legacy_parent_family_cannot_cross_reassigned_family_ids():
    a = team("a", list("abcdef")); b = team("b", list("ghijkl"))
    for i, row in enumerate((a, b)):
        row["family_id"] = str(i)
        row["split"] = ("train", "final")[i]
        row["sources"][0]["parent_family_id"] = "legacy-shared-family"
    with pytest.raises(ValueError, match="leakage"):
        assert_no_leakage([a, b])


def test_assignment_is_input_order_independent_and_does_not_relabel_old_holdouts():
    inputs = [team(str(i), [f"s{i}-{j}" for j in range(6)]) for i in range(20)]
    args = {"seed": 42, "fractions": {"train":.8,"development":.1,"final":.1}}
    a, _ = group_and_split(copy.deepcopy(inputs), **args)
    b, _ = group_and_split(list(reversed(copy.deepcopy(inputs))), **args)
    assert [(t["semantic_team_id"],t["family_id"],t["split"]) for t in a] == [(t["semantic_team_id"],t["family_id"],t["split"]) for t in b]
    assert len([t for t in a if t["split"] == "train"]) == 16


def make_manifest(tmp_path, split="train"):
    t = team("source", list("abcdef"))
    t.update(family_id="family", split=split)
    original = tmp_path / "original.txt"; original.write_bytes(b"source bytes")
    t["sources"][0]["original_paste"] = {"path": str(original), "sha256": file_hash(original)}
    data = corpus_manifest([t], split=split, engine={"tree_sha256":"engine"}, format_id="derived-test", protocol={})
    path = tmp_path / "corpus.json"; write_json(path,data)
    return path, data


def test_reader_requires_hash_and_engine_and_checks_original_bytes(tmp_path):
    path,_ = make_manifest(tmp_path)
    kwargs = {"expected_sha256":file_hash(path), "engine_tree_sha256":"engine", "required_split":"train"}
    assert len(load_corpus_manifest(path,**kwargs)["teams"]) == 1
    with pytest.raises(ValueError, match="hash mismatch"):
        load_corpus_manifest(path,**{**kwargs,"expected_sha256":"bad"})
    with pytest.raises(ValueError, match="engine"):
        load_corpus_manifest(path,**{**kwargs,"engine_tree_sha256":"other"})
    (tmp_path / "original.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        load_corpus_manifest(path,**kwargs)


def test_reader_cannot_open_final_without_explicit_access(tmp_path):
    path,_ = make_manifest(tmp_path,split="final")
    kwargs = {"expected_sha256":file_hash(path), "engine_tree_sha256":"engine"}
    with pytest.raises(ValueError, match="Sealed"):
        load_corpus_manifest(path,**kwargs)
    assert load_corpus_manifest(path,**kwargs,allow_sealed=True)["split"] == "final"


@pytest.mark.parametrize("mutation", ["unseal", "wrong_core", "duplicates", "smoke_final"])
def test_reader_rejects_broken_split_and_semantic_contracts(tmp_path, mutation):
    path,data = make_manifest(tmp_path,split="final")
    if mutation == "unseal": data["sealed"] = False
    if mutation == "wrong_core": data["teams"][0]["sets"][0]["core_id"] = "bad"
    if mutation == "duplicates": data["teams"] *= 2
    if mutation == "smoke_final": data.update(split="smoke",sealed=False)
    write_json(path,data)
    with pytest.raises(ValueError):
        load_corpus_manifest(path,expected_sha256=file_hash(path),engine_tree_sha256="engine",allow_sealed=True)


def test_original_cache_corruption_is_not_silently_refetched(tmp_path):
    url="https://pokepast.es/0123456789abcdef"
    paste=tmp_path / "0123456789abcdef.txt"; paste.write_bytes(b"source")
    write_json(paste.with_suffix(".json"),{"url":url+"/raw","sha256":"bad","status":"retrieved"})
    limits={"max_downloads":1,"download_workers":1}
    with pytest.raises(ValueError,match="cache corrupted"):
        fetch_originals([{"public_url":url}],tmp_path,limits,allow_fetch=False)


def test_engine_changed_import_is_rejected_even_when_entry_file_matches(tmp_path):
    (tmp_path/"dist").mkdir()
    entry=tmp_path/"dist/index.js"; entry.write_text("index")
    imported=tmp_path/"dist/moves.js"; imported.write_text("old")
    files=[{"path":p.relative_to(tmp_path).as_posix(),"sha256":file_hash(p)} for p in (entry,imported)]
    manifest=tmp_path/"engine.json"
    write_json(manifest,{"runtime_tree":{"root":str(tmp_path),"files":files,"tree_sha256":digest(files)},
                         "pin_discrepancies":[],"rebuild":{"mismatches":[]},"actual":{}})
    assert verify_engine_manifest(manifest,tmp_path)["verified_files"] == 2
    imported.write_text("new")
    with pytest.raises(ValueError,match="content changed"):
        verify_engine_manifest(manifest,tmp_path)
