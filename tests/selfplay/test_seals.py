import copy

import pytest

from src.doubles.selfplay.corpus import group_and_split
from src.doubles.selfplay.seals import (append_generation, assign_with_seals, empty_registry,
                                        registry_envelope, seal_keys, validate_registry)
from src.doubles.selfplay.seals import merge_diagnostic_histories,quarantined_keys
from src.doubles.selfplay.provenance import digest,file_hash,write_json
from test_corpus import team

FRACTIONS={"train":.8,"development":.1,"final":.1}


def test_incremental_extension_preserves_all_prior_p1_assignments():
    rows=[team(str(i),[f"s{i}-{j}" for j in range(6)]) for i in range(20)]
    first,_=group_and_split(rows,seed=42,fractions=FRACTIONS)
    original={t["semantic_team_id"]:t["split"] for t in first}
    added=[team(str(i),[f"s{i}-{j}" for j in range(6)]) for i in range(20,100)]
    direct,_=group_and_split(copy.deepcopy(first+added),seed=42,fractions=FRACTIONS)
    assert all(t["split"]==original[t["semantic_team_id"]] for t in direct if t["semantic_team_id"] in original)
    registry=append_generation(empty_registry(),first,{"test_generation":1})
    for t in first: t.pop("split"); t.pop("family_id")
    new,_,q=assign_with_seals(first+added,registry,seed=42,fractions=FRACTIONS)
    assert not q
    assert all(t["split"]==original[t["semantic_team_id"]] for t in new if t["semantic_team_id"] in original)


def test_trained_to_final_bridge_is_quarantined_without_relabeling_old_teams():
    a=team("a",list("abcdef")); b=team("b",list("abcdgh"))
    a.update(split="train",family_id="old-train"); b.update(split="final",family_id="old-final")
    registry=append_generation(empty_registry(),[a,b],{"test_generation":1})
    payload={k:copy.deepcopy(v) for k,v in registry.items() if k!="registry_sha256"}
    payload["training_exposures"].append({"keys":seal_keys(a),"training_run_sha256":"explicit-test-training"})
    registry=registry_envelope(payload)
    bridge=team("bridge",list("abcdeg"))
    rows,_,q=assign_with_seals([a,b,bridge],registry,seed=1,fractions=FRACTIONS)
    assert len(q)==1 and q[0]["semantic_team_id"]==bridge["semantic_team_id"]
    assert {t["family_id"]:t["split"] for t in rows}
    assert {t["semantic_team_id"]:t["split"] for t in rows}=={a["semantic_team_id"]:"train",b["semantic_team_id"]:"final"}
    new=append_generation(registry,rows,{"test_generation":2})
    assert new["assignments"][:2]==registry["assignments"]
    assert new["training_exposures"]==registry["training_exposures"]


def test_family_aliases_survive_new_variant_and_order_changes():
    a=team("a",list("abcdef")); a.update(split="final",family_id="old-family")
    registry=append_generation(empty_registry(),[a],{"test_generation":1})
    b=team("b",list("abcdeg"))
    x,_,_=assign_with_seals([a,b],registry,seed=2,fractions=FRACTIONS)
    y,_,_=assign_with_seals([b,a],registry,seed=2,fractions=FRACTIONS)
    assert x==y
    assert {t["split"] for t in x}=={"final"}
    assert all("old-family" in t["family_aliases"] for t in x)
    assert all(t["family_id"]!="old-family" for t in x)


def test_actual_exposure_cannot_be_declared_clean_final():
    a=team("a",list("abcdef")); a.update(split="final",family_id="final")
    registry=append_generation(empty_registry(),[a],{"test_generation":1})
    payload={k:v for k,v in registry.items() if k!="registry_sha256"}
    payload["training_exposures"].append({"keys":seal_keys(a)})
    corrupt=registry_envelope(payload)
    with pytest.raises(ValueError,match="exposure"):
        validate_registry(corrupt,corrupt["registry_sha256"])


def test_conflicting_diagnostic_branches_are_preserved_and_retired_not_reassigned(tmp_path):
    a=team("a",list("abcdef"));a.update(split="train",family_id="a")
    b=team("b",list("ghijkl"));b.update(split="development",family_id="b")
    root=append_generation(empty_registry(),[a],{"test":0})
    left=append_generation(root,[a,b],{"test":1})
    b2=copy.deepcopy(b);b2.update(split="train",family_id="changed-b")
    right=append_generation(root,[a,b2],{"test":2})
    refs=[]
    for i,r in enumerate((left,right)):
        rp=tmp_path/f"seals-{i}.json";write_json(rp,r)
        payload={"resolved_config":{"seal_registry":{"path":str(rp),"sha256":file_hash(rp),"registry_sha256":r["registry_sha256"]}}}
        run={**payload,"manifest_sha256":digest(payload)};p=tmp_path/f"run-{i}.json";write_json(p,run)
        refs.append({"path":str(p),"manifest_sha256":run["manifest_sha256"]})
    merged=merge_diagnostic_histories(root,refs,tmp_path)
    assert all(entry in merged["assignments"] for r in (left,right) for entry in r["assignments"])
    assert quarantined_keys(merged).intersection(seal_keys(b))
    assert not quarantined_keys(merged).intersection(seal_keys(a))
    rows,_,q=assign_with_seals([a,b],merged,seed=1,fractions=FRACTIONS)
    assert rows[0]["semantic_team_id"]==a["semantic_team_id"] and len(q)==1
    assert len(merged["training_exposures"])==0


def test_primary_and_aggregator_duplicate_is_one_team_with_both_sources():
    from src.doubles.selfplay.corpus import merge_admitted_teams
    a=team("primary",list("abcdef"));b=copy.deepcopy(a)
    a["sources"][0]["source"]={"collection":"limitless-public-ots"}
    b["sources"]=[{"source_url":"aggregator-paste","parent_family_id":None,"source":{"collection":"metavgc"}}]
    merged=merge_admitted_teams([a,b,b])
    assert len(merged)==1 and len(merged[0]["sources"])==2
    assert {s["source"]["collection"] for s in merged[0]["sources"]}=={"limitless-public-ots","metavgc"}
    assert len(a["sources"])==1
